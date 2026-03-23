"""Stage C: Wan T2V video generation.

Two modes:
  - generate()            → Vanilla text-to-video (baseline)
  - generate_with_lora()  → VChain: load LoRA checkpoint, use concat_prompt

Memory strategy (32GB RAM, 8GB VRAM):
  The UMT5-XXL text encoder is ~22GB on disk (~9.4GB in fp16).
  Loading it simultaneously with the transformer (~5.3GB) can exhaust RAM.
  Solution: two-phase loading — encode prompt first, then load pipeline
  without the text encoder and pass pre-computed prompt_embeds.
"""

import gc
import os
from pathlib import Path

import torch
import yaml
from diffusers import WanPipeline, UniPCMultistepScheduler
from diffusers.utils import export_to_video
from dotenv import load_dotenv

from .schemas import ChainOfThoughts

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _encode_prompt(
    prompt: str,
    model_id: str,
    dtype: torch.dtype,
    guidance_scale: float,
    hf_token: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1: Load only the text encoder, encode prompt, return embeddings.

    After encoding, the text encoder is deleted to free ~9.4GB of RAM
    before loading the transformer.

    IMPORTANT: Must replicate WanPipeline._get_t5_prompt_embeds exactly:
      1) pass attention_mask to text_encoder
      2) truncate to real token length, zero-pad the rest
      3) clean prompt text
    Otherwise padding tokens produce garbage embeddings that corrupt generation.
    """
    print("  [Phase 1] Loading text encoder to encode prompt...")
    from transformers import AutoTokenizer, UMT5EncoderModel

    # Import prompt_clean from diffusers (same as WanPipeline uses)
    try:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    except ImportError:
        prompt_clean = lambda x: x  # fallback

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, subfolder="tokenizer", token=hf_token,
    )
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder",
        torch_dtype=dtype, token=hf_token,
        low_cpu_mem_usage=True,
    )

    # Encode on CPU (text encoder is too large for 8GB GPU)
    text_encoder.eval()
    max_length = 226  # WanPipeline default

    def _encode_single(text: str) -> torch.Tensor:
        """Encode a single prompt, matching WanPipeline._get_t5_prompt_embeds."""
        text = prompt_clean(text)
        text_inputs = tokenizer(
            [text],  # must be list, matching pipeline behavior
            max_length=max_length,
            padding="max_length",
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = text_inputs.input_ids
        mask = text_inputs.attention_mask

        # Key fix: pass attention_mask to text encoder (2nd positional arg)
        with torch.no_grad():
            embeds = text_encoder(input_ids, mask).last_hidden_state

        embeds = embeds.to(dtype=dtype)

        # Key fix: truncate to real tokens, zero-pad the rest
        # This zeroes out padding token embeddings that would corrupt generation
        seq_len = mask.gt(0).sum(dim=1).long()
        embeds = [u[:v] for u, v in zip(embeds, seq_len)]
        embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_length - u.size(0), u.size(1))]) for u in embeds],
            dim=0,
        )
        return embeds

    prompt_embeds = _encode_single(prompt)

    # Encode negative prompt (empty string) for classifier-free guidance
    if guidance_scale > 1.0:
        negative_prompt_embeds = _encode_single("")
    else:
        negative_prompt_embeds = None

    # Free text encoder (~9.4GB fp16)
    del text_encoder, tokenizer
    gc.collect()
    print("  [Phase 1] Text encoder freed.")

    return prompt_embeds, negative_prompt_embeds


def _build_pipeline_no_text_encoder(
    config: dict,
) -> WanPipeline:
    """Phase 2: Load pipeline WITHOUT text encoder (saves ~9.4GB RAM).

    Only loads transformer + VAE + scheduler.
    Uses sequential_cpu_offload for 8GB VRAM GPUs.
    """
    video_cfg = config["video"]
    mem_cfg = config["memory"]
    model_id = video_cfg["base_model"]
    dtype = getattr(torch, video_cfg["torch_dtype"])
    hf_token = os.getenv("HF_TOKEN")

    # Select GPU from config (default cuda:0)
    device_str = video_cfg.get("device", "cuda:0")
    gpu_id = int(device_str.split(":")[-1]) if ":" in device_str else 0

    gpu_name = torch.cuda.get_device_properties(gpu_id).name
    print(f"  [Phase 2] Loading pipeline (transformer + VAE only) -> {device_str} ({gpu_name})")

    pipe = WanPipeline.from_pretrained(
        model_id,
        text_encoder=None,
        tokenizer=None,
        torch_dtype=dtype,
        token=hf_token,
    )

    # Keep VAE in fp16 (float32 decode OOMs on 8GB VRAM at 480x832)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if mem_cfg.get("enable_cpu_offload"):
        pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)

    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    return pipe


def generate(
    prompt: str,
    config: dict | None = None,
    num_frames: int | None = None,
    seed: int = 42,
) -> Path:
    """Generate a video from a text prompt and return the output path.

    Uses two-phase loading to fit within 32GB RAM + 8GB VRAM.
    """
    config = config or load_config()
    video_cfg = config["video"]
    model_id = video_cfg["base_model"]
    dtype = getattr(torch, video_cfg["torch_dtype"])
    hf_token = os.getenv("HF_TOKEN")

    # Phase 1: encode prompt (text encoder only)
    prompt_embeds, negative_prompt_embeds = _encode_prompt(
        prompt, model_id, dtype, video_cfg["guidance_scale"], hf_token,
    )

    # Phase 2: load pipeline without text encoder
    pipe = _build_pipeline_no_text_encoder(config)

    frames = num_frames or video_cfg["num_frames"]
    out_dir = ROOT / config["paths"]["videos_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator(device="cpu").manual_seed(seed)

    print(f"  Generating {frames} frames...")
    output = pipe(
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        height=video_cfg["height"],
        width=video_cfg["width"],
        num_frames=frames,
        num_inference_steps=video_cfg["num_inference_steps"],
        guidance_scale=video_cfg["guidance_scale"],
        generator=generator,
    )

    out_path = out_dir / "output.mp4"
    export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])

    del pipe
    torch.cuda.empty_cache()
    gc.collect()

    return out_path


# ── VChain: LoRA-loaded video generation ─────────────────────────────


def generate_with_lora(
    chain: ChainOfThoughts,
    lora_path: str | Path,
    config: dict | None = None,
    output_name: str = "vchain_output",
    seed: int = 42,
    lora_scale: float | None = None,
) -> Path:
    """Generate video using the VChain concat_prompt with a LoRA-tuned model.

    Uses two-phase loading to avoid RAM exhaustion.

    lora_scale: LoRA adapter weight (0.0-1.0). Default from config or 0.3.
        The LoRA is trained on single-frame latents (T=1), so full scale (1.0)
        can corrupt temporal coherence at longer frame counts (81+).
        Scale 0.3 preserves good visual quality while maintaining motion.
    """
    config = config or load_config()
    video_cfg = config["video"]
    mem_cfg = config["memory"]
    model_id = video_cfg["base_model"]
    dtype = getattr(torch, video_cfg["torch_dtype"])
    hf_token = os.getenv("HF_TOKEN")

    # LoRA scale: from arg > config > default 0.3
    if lora_scale is None:
        lora_scale = config.get("vchain", {}).get("lora_scale", 0.3)

    prompt = chain.concat_prompt
    print(f"  [C1] Prompt: {prompt[:150]}...")

    # Phase 1: encode prompt
    prompt_embeds, negative_prompt_embeds = _encode_prompt(
        prompt, model_id, dtype, video_cfg["guidance_scale"], hf_token,
    )

    # Phase 2: load pipeline without text encoder + apply LoRA
    pipe = _build_pipeline_no_text_encoder(config)
    pipe.load_lora_weights(str(lora_path), weight_name="pytorch_lora_weights.safetensors")
    # Scale down LoRA to preserve temporal coherence (trained on T=1, used at T=81)
    adapter_name = list(pipe.get_list_adapters().get("transformer", []))[0]
    pipe.set_adapters([adapter_name], adapter_weights=[lora_scale])
    print(f"  [C1] LoRA loaded from: {lora_path} (scale={lora_scale})")

    out_dir = ROOT / config["paths"]["videos_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator(device="cpu").manual_seed(seed)

    print(f"  [C2] Generating video ({video_cfg['num_frames']} frames)...")
    output = pipe(
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        height=video_cfg["height"],
        width=video_cfg["width"],
        num_frames=video_cfg["num_frames"],
        num_inference_steps=video_cfg["num_inference_steps"],
        guidance_scale=video_cfg["guidance_scale"],
        generator=generator,
    )

    out_path = out_dir / f"{output_name}.mp4"
    export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])
    print(f"  [C3] Video saved: {out_path}")

    pipe.unload_lora_weights()
    del pipe
    torch.cuda.empty_cache()
    gc.collect()

    return out_path
