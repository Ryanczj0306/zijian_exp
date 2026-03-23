"""Stage B: LoRA Training — uses pre-encoded text embeddings (no text encoder needed).

Usage:
  python step_b_train.py <case_id> [--steps 500] [--smoke]

Requires: step_encode_texts.py was run first.
Reads: outputs/text_embeds/<case_id>/keyframe_embeds.pt
Saves: outputs/lora_checkpoints/<case_id>_lora/
"""
import sys, os, gc, json, time, random, argparse, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from pathlib import Path
import torch
import yaml
from tqdm import tqdm

ROOT = Path(os.path.dirname(__file__)).parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 20

    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    video_cfg = config["video"]
    vchain_cfg = config["vchain"]
    model_id = video_cfg["base_model"]
    device = video_cfg.get("device", "cuda:0")
    h, w = video_cfg["height"], video_cfg["width"]

    # ── Load pre-encoded text embeddings ──
    embed_dir = ROOT / "outputs" / "text_embeds" / args.case_id
    assert (embed_dir / "keyframe_embeds.pt").exists(), \
        f"Run step_encode_texts.py {args.case_id} first!"

    print(f"[B] Loading pre-encoded text embeddings from {embed_dir}")
    text_embeds_cache = torch.load(embed_dir / "keyframe_embeds.pt", weights_only=True)
    print(f"[B] {len(text_embeds_cache)} keyframe embeddings loaded (no text encoder needed!)")

    # ── Load chain for keyframe image paths ──
    from src.schemas import ChainOfThoughts, VisualThought
    chain_path = ROOT / "outputs" / "visual_thoughts" / args.case_id / f"{args.case_id}_chain.json"
    if not chain_path.exists():
        chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
    chain_data = json.loads(chain_path.read_text())
    chain = ChainOfThoughts(
        user_prompt=chain_data["user_prompt"],
        consequences=chain_data["consequences"],
        visual_thoughts=[VisualThought(**vt) for vt in chain_data["visual_thoughts"]],
        concat_prompt=chain_data["concat_prompt"],
    )

    # ── Pre-cache latents (VAE encode keyframe images) ──
    from diffusers import AutoencoderKLWan
    from torchvision import transforms
    from PIL import Image

    print(f"[B] Pre-caching latents: loading VAE -> {device}...")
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

    latent_list = []
    for vt in chain.visual_thoughts:
        img = Image.open(vt.image_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(device).unsqueeze(2)
        with torch.no_grad():
            latent = vae.encode(img_tensor).latent_dist.sample()
        latent_list.append(latent.squeeze(0).cpu())
        print(f"  Encoded keyframe {vt.index}: {latent.shape}")

    del vae
    torch.cuda.empty_cache()
    gc.collect()
    print(f"[B] VAE deleted, {len(latent_list)} latents cached")

    # ── Load transformer + inject LoRA ──
    from diffusers import WanTransformer3DModel
    from peft import LoraConfig, get_peft_model

    print(f"[B] Loading transformer -> {device}...")
    transformer = WanTransformer3DModel.from_pretrained(
        model_id, subfolder="transformer",
        torch_dtype=torch.float16, low_cpu_mem_usage=True,
    )
    transformer = transformer.to(device)

    if vchain_cfg.get("gradient_checkpointing", True):
        transformer.enable_gradient_checkpointing()

    # LoRA config — target all attention
    target_modules = ["to_q", "to_k", "to_v", "to_out.0"]
    lora_cfg = LoraConfig(
        r=vchain_cfg["lora_rank"],
        lora_alpha=vchain_cfg["lora_alpha"],
        target_modules=target_modules,
        lora_dropout=0.0,
    )
    transformer = get_peft_model(transformer, lora_cfg)
    transformer.print_trainable_parameters()

    # ── Training loop ──
    lr = vchain_cfg["learning_rate"]
    log_every = vchain_cfg.get("log_every", 10)
    print(f"[B] Training: {args.steps} steps, lr={lr}, rank={vchain_cfg['lora_rank']}")

    optimizer = torch.optim.AdamW(transformer.parameters(), lr=lr)
    transformer.train()
    running_loss = 0.0

    pbar = tqdm(range(1, args.steps + 1), desc="  LoRA", unit="step")
    for step in pbar:
        idx = random.randint(0, len(latent_list) - 1)
        x1 = latent_list[idx].unsqueeze(0).to(device, dtype=torch.float16)
        text_emb = text_embeds_cache[idx].to(device, dtype=torch.float16)

        x0 = torch.randn_like(x1)
        logit_t = torch.randn(1, device=device, dtype=torch.float16)
        t = torch.sigmoid(logit_t)
        xt = t * x1 + (1 - t) * x0
        v_target = x1 - x0

        v_pred = transformer(
            hidden_states=xt, timestep=t.expand(1),
            encoder_hidden_states=text_emb, return_dict=False,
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

    # ── Save checkpoint ──
    out_dir = ROOT / "outputs" / "lora_checkpoints" / f"{args.case_id}_lora"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save peft format
    transformer.save_pretrained(out_dir)

    # Save diffusers-compatible format
    from safetensors.torch import save_file
    peft_sd = {k: v for k, v in transformer.state_dict().items() if "lora_" in k}
    diffusers_sd = {}
    for k, v in peft_sd.items():
        new_key = k.replace("base_model.model.", "transformer.")
        new_key = re.sub(r"(\.lora_[AB])\.[^.]+(?:\.[^.]+)*\.(weight)", r"\1.\2", new_key)
        diffusers_sd[new_key] = v
    save_file(diffusers_sd, str(out_dir / "pytorch_lora_weights.safetensors"))

    print(f"\n[B] LoRA saved: {out_dir} ({len(diffusers_sd)} keys)")

    # Save status
    status_dir = ROOT / "outputs" / "eval" / args.case_id
    status_dir.mkdir(parents=True, exist_ok=True)
    (status_dir / "stage_b_done.json").write_text(json.dumps({
        "case_id": args.case_id, "status": "completed",
        "train_steps": args.steps, "lora_path": str(out_dir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))

    del transformer, optimizer
    torch.cuda.empty_cache()
    gc.collect()
    print("[B] DONE")

if __name__ == "__main__":
    main()
