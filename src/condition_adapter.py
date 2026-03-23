"""Condition Adapter — two modes:

Phase 1 (VChain): Sparse Inference-Time Tuning — LoRA fine-tune Wan DiT on visual thoughts.
Phase 2 (legacy): Convert storyboard bounding boxes to condition frames for ControlNet.

Memory strategy for LoRA training (CRITICAL for 8GB VRAM):
  1. Load VAE → encode all keyframe images to latents → save to CPU → delete VAE
  2. Load DiT transformer → inject LoRA → train on pre-cached latents → save checkpoint
"""

import gc
import random
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw
from torchvision import transforms

from .schemas import BoundingBox, ChainOfThoughts, Storyboard

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════════
# Phase 1: VChain Sparse Inference-Time Tuning
# ══════════════════════════════════════════════════════════════════════


def _precache_latents(
    chain: ChainOfThoughts,
    config: dict,
) -> list[tuple[torch.Tensor, str]]:
    """Encode all keyframe images through Wan-VAE, return (latent, caption) pairs on CPU.

    After encoding, the VAE is deleted and GPU memory is freed.
    """
    from diffusers import AutoencoderKLWan

    video_cfg = config["video"]
    model_id = video_cfg["base_model"]
    h, w = video_cfg["height"], video_cfg["width"]
    device = video_cfg.get("device", "cuda:0")

    print(f"  [B1] Pre-caching latents: loading VAE -> {device}...")
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32,
    )
    vae = vae.to(device)
    vae.eval()

    preprocess = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    pairs: list[tuple[torch.Tensor, str]] = []
    for vt in chain.visual_thoughts:
        img = Image.open(vt.image_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(device)  # [1, 3, H, W]

        # Wan-VAE expects video: [B, C, T, H, W] — single image = T=1
        img_tensor = img_tensor.unsqueeze(2)  # [1, 3, 1, H, W]

        with torch.no_grad():
            latent = vae.encode(img_tensor).latent_dist.sample()

        # Use concise_caption for first frame, caption for rest (per VChain paper)
        caption = vt.concise_caption if (vt.index == 0 and vt.concise_caption) else vt.caption
        pairs.append((latent.squeeze(0).cpu(), caption))  # [C, 1, H', W'] on CPU
        print(f"       Encoded keyframe {vt.index}: latent {latent.shape}")

    # Free VAE
    del vae
    torch.cuda.empty_cache()
    gc.collect()
    print(f"  [B1] VAE deleted, {len(pairs)} latents cached on CPU")

    return pairs


def sparse_tune(
    chain: ChainOfThoughts,
    config: dict | None = None,
    name: str = "vchain",
) -> Path:
    """Sparse Inference-Time Tuning: LoRA fine-tune Wan DiT on keyframe latents.

    Returns the path to the saved LoRA checkpoint directory.
    """
    from peft import LoraConfig, get_peft_model

    config = config or load_config()
    video_cfg = config["video"]
    vchain_cfg = config["vchain"]

    model_id = video_cfg["base_model"]
    lora_rank = vchain_cfg["lora_rank"]
    lora_alpha = vchain_cfg["lora_alpha"]
    lr = vchain_cfg["learning_rate"]
    train_steps = vchain_cfg["train_steps"]
    log_every = vchain_cfg.get("log_every", 10)
    use_gc = vchain_cfg.get("gradient_checkpointing", True)

    # ── Step B1: Pre-cache latents ──
    latent_pairs = _precache_latents(chain, config)

    # ── Step B2: Load text encoder, encode captions, then load transformer ──
    # Two-phase loading to avoid RAM exhaustion (text encoder = ~9.4GB fp16)
    from transformers import AutoTokenizer, UMT5EncoderModel

    # Import prompt_clean from diffusers (same as WanPipeline uses)
    try:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    except ImportError:
        prompt_clean = lambda x: x

    print("  [B2] Loading text encoder to pre-encode captions...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder",
        torch_dtype=torch.float16, low_cpu_mem_usage=True,
    )
    text_encoder.eval()

    max_seq_len = 226  # WanPipeline default

    # Encode all captions on CPU, matching WanPipeline._get_t5_prompt_embeds exactly:
    # 1) prompt_clean  2) attention_mask  3) seq_lens truncation + zero-padding
    text_embeds_cache: list[torch.Tensor] = []
    for _, caption in latent_pairs:
        caption = prompt_clean(caption)
        tokens = tokenizer(
            [caption], max_length=max_seq_len,
            padding="max_length", truncation=True,
            add_special_tokens=True, return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids
        mask = tokens.attention_mask

        with torch.no_grad():
            text_emb = text_encoder(input_ids, mask).last_hidden_state

        text_emb = text_emb.to(dtype=torch.float16)

        # Truncate to real tokens, zero-pad rest (critical!)
        seq_len = mask.gt(0).sum(dim=1).long()
        text_emb = [u[:v] for u, v in zip(text_emb, seq_len)]
        text_emb = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in text_emb],
            dim=0,
        )
        text_embeds_cache.append(text_emb.cpu())

    # Free text encoder (~9.4GB)
    del text_encoder, tokenizer
    gc.collect()
    print(f"       Text embeddings cached for {len(text_embeds_cache)} captions")

    # Load transformer separately (now that text encoder is freed)
    from diffusers import WanTransformer3DModel
    print("  [B2] Loading Wan transformer for LoRA training...")
    transformer = WanTransformer3DModel.from_pretrained(
        model_id, subfolder="transformer",
        torch_dtype=torch.float16, low_cpu_mem_usage=True,
    )
    device = video_cfg.get("device", "cuda:0")
    transformer = transformer.to(device)

    if use_gc:
        transformer.enable_gradient_checkpointing()

    # Target selection: "cross_attn" only adapts text-conditioning path (attn2),
    # preserving temporal self-attention (attn1). "all" adapts both.
    lora_target = vchain_cfg.get("lora_target", "cross_attn")
    if lora_target == "cross_attn":
        target_modules = [
            r"blocks\.\d+\.attn2\.to_q",
            r"blocks\.\d+\.attn2\.to_k",
            r"blocks\.\d+\.attn2\.to_v",
            r"blocks\.\d+\.attn2\.to_out\.0",
        ]
        print(f"       LoRA target: cross-attention only (attn2)")
    else:
        target_modules = ["to_q", "to_k", "to_v", "to_out.0"]
        print(f"       LoRA target: all attention (attn1 + attn2)")

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.0,
    )
    transformer = get_peft_model(transformer, lora_cfg)
    transformer.print_trainable_parameters()

    # ── Step B3: Training loop (flow-matching objective) ──
    from tqdm import tqdm

    print(f"  [B3] LoRA training: {train_steps} steps, lr={lr}, rank={lora_rank}")
    optimizer = torch.optim.AdamW(transformer.parameters(), lr=lr)

    transformer.train()
    running_loss = 0.0

    pbar = tqdm(range(1, train_steps + 1), desc="  LoRA training", unit="step")
    for step in pbar:
        idx = random.randint(0, len(latent_pairs) - 1)
        x1 = latent_pairs[idx][0].unsqueeze(0).to(device, dtype=torch.float16)
        text_emb = text_embeds_cache[idx].to(device, dtype=torch.float16)

        # Sample noise
        x0 = torch.randn_like(x1)

        # Sample timestep from logit-normal distribution
        logit_t = torch.randn(1, device=device, dtype=torch.float16)
        t = torch.sigmoid(logit_t)

        # Noised latent: xt = t * x1 + (1-t) * x0
        xt = t * x1 + (1 - t) * x0

        # Target velocity: v = x1 - x0
        v_target = x1 - x0

        # Forward pass
        v_pred = transformer(
            hidden_states=xt,
            timestep=t.expand(1),
            encoder_hidden_states=text_emb,
            return_dict=False,
        )[0]

        loss = torch.nn.functional.mse_loss(v_pred, v_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if step % log_every == 0:
            avg = running_loss / log_every
            pbar.set_postfix(loss=f"{avg:.4f}")
            running_loss = 0.0
    pbar.close()

    # ── Step B4: Save LoRA checkpoint (diffusers-compatible format) ──
    out_dir = ROOT / config["paths"]["lora_checkpoints_dir"] / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save peft format (for reference)
    transformer.save_pretrained(out_dir)

    # Also save diffusers-compatible format:
    # peft keys: base_model.model.blocks.0.attn1.to_k.lora_A.default.weight
    # diffusers expects: transformer.blocks.0.attn1.to_k.lora_A.weight
    # Must strip adapter name ("default" or "default_0") from between lora_X and .weight
    import re
    from safetensors.torch import save_file
    peft_sd = {
        k: v for k, v in transformer.state_dict().items()
        if "lora_" in k
    }
    diffusers_sd = {}
    for k, v in peft_sd.items():
        # 1) Strip "base_model.model." prefix → "transformer." prefix
        new_key = k.replace("base_model.model.", "transformer.")
        # 2) Strip adapter name: .lora_A.default_0.default. → .lora_A.
        #    or .lora_A.default. → .lora_A.  etc.
        new_key = re.sub(r"(\.lora_[AB])\.[^.]+(?:\.[^.]+)*\.(weight)", r"\1.\2", new_key)
        diffusers_sd[new_key] = v
    # Debug: show sample key transformation
    if peft_sd:
        sample_old = next(iter(peft_sd.keys()))
        sample_new = next(iter(diffusers_sd.keys()))
        print(f"       Key transform: {sample_old}")
        print(f"                   -> {sample_new}")
    diffusers_path = out_dir / "pytorch_lora_weights.safetensors"
    save_file(diffusers_sd, str(diffusers_path))
    print(f"  [B4] LoRA checkpoint saved: {out_dir}")
    print(f"       Diffusers-compatible: {diffusers_path} ({len(diffusers_sd)} keys)")

    # Cleanup
    del transformer, optimizer, text_embeds_cache, latent_pairs
    torch.cuda.empty_cache()
    gc.collect()

    return out_dir


# ══════════════════════════════════════════════════════════════════════
# Phase 2 (legacy): Storyboard → ControlNet condition frames
# ══════════════════════════════════════════════════════════════════════


def interpolate_bboxes(storyboard: Storyboard, total_frames: int) -> dict[str, list[BoundingBox | None]]:
    """Linearly interpolate bounding boxes between keyframes for each entity."""
    keyframes = sorted(storyboard.keyframes, key=lambda kf: kf.frame_index)
    result: dict[str, list[BoundingBox | None]] = {eid: [None] * total_frames for eid in storyboard.entities}

    for entity_id in storyboard.entities:
        anchors: list[tuple[int, BoundingBox]] = []
        for kf in keyframes:
            for bb in kf.bounding_boxes:
                if bb.entity_id == entity_id:
                    anchors.append((kf.frame_index, bb))
                    break

        if not anchors:
            continue

        for frame_idx, bb in anchors:
            if 0 <= frame_idx < total_frames:
                result[entity_id][frame_idx] = bb

        for i in range(len(anchors) - 1):
            f1, bb1 = anchors[i]
            f2, bb2 = anchors[i + 1]
            if f2 <= f1:
                continue
            for f in range(f1 + 1, min(f2, total_frames)):
                t = (f - f1) / (f2 - f1)
                result[entity_id][f] = BoundingBox(
                    entity_id=entity_id,
                    label=bb1.label,
                    x=bb1.x + t * (bb2.x - bb1.x),
                    y=bb1.y + t * (bb2.y - bb1.y),
                    width=bb1.width + t * (bb2.width - bb1.width),
                    height=bb1.height + t * (bb2.height - bb1.height),
                )

    return result


def render_condition_frame(bboxes: list[BoundingBox], width: int, height: int) -> Image.Image:
    """Render bounding boxes as white rectangles on a black canvas."""
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    for bbox in bboxes:
        x1 = int(bbox.x * width)
        y1 = int(bbox.y * height)
        x2 = int((bbox.x + bbox.width) * width)
        y2 = int((bbox.y + bbox.height) * height)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 255), width=3)
    return img


def generate_conditions(storyboard: Storyboard, config: dict | None = None, save: bool = True) -> list[Image.Image]:
    """Generate all condition frames from a storyboard (Phase 2 / ControlNet)."""
    config = config or load_config()
    video_cfg = config["video"]
    total_frames = video_cfg["num_frames"]
    w, h = video_cfg["width"], video_cfg["height"]

    entity_tracks = interpolate_bboxes(storyboard, total_frames)

    condition_frames: list[Image.Image] = []
    for f in range(total_frames):
        frame_bboxes = []
        for entity_id in storyboard.entities:
            bb = entity_tracks[entity_id][f]
            if bb is not None:
                frame_bboxes.append(bb)
        condition_frames.append(render_condition_frame(frame_bboxes, w, h))

    if save:
        out_dir = ROOT / config["paths"]["conditions_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(condition_frames):
            frame.save(out_dir / f"condition_{i:04d}.png")

    return condition_frames
