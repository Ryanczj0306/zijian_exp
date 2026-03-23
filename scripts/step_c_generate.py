"""Stage C: Video Generation — uses pre-encoded text embeddings (no text encoder needed).

Usage:
  python step_c_generate.py <case_id> --mode vchain      [--steps 50] [--frames 81] [--smoke]
  python step_c_generate.py <case_id> --mode baseline_a   [--steps 50] [--frames 81] [--smoke]
  python step_c_generate.py <case_id> --mode baseline_b   [--steps 50] [--frames 81] [--smoke]
  python step_c_generate.py <case_id> --mode baseline_c   [--steps 50] [--frames 81] [--smoke]

Modes:
  vchain      — LoRA-loaded generation with concat chain prompt
  baseline_a  — Vanilla T2V with SHORT user prompt (no CoT, no LoRA)
  baseline_b  — Vanilla T2V with FULL concat chain prompt (dense text, no LoRA)
  baseline_c  — VAE-init generation: first keyframe latent blended at frame 0 + concat prompt (no LoRA)

Requires: step_encode_texts.py was run first.
Reads: outputs/text_embeds/<case_id>/prompt_embeds.pt (concat chain)
       outputs/text_embeds/<case_id>/short_prompt_embeds.pt (original user prompt, for baseline_a)
"""
import sys, os, gc, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from pathlib import Path
import torch
import numpy as np
import yaml

ROOT = Path(os.path.dirname(__file__)).parent

# Legacy alias: "baseline" maps to "baseline_b" for backwards compat
ALL_MODES = ["vchain", "baseline", "baseline_a", "baseline_b", "baseline_c"]


def _load_first_keyframe_latent(case_id, config, device):
    """Encode the first keyframe image through VAE → latent for Baseline C."""
    from diffusers import AutoencoderKLWan
    from torchvision import transforms
    from PIL import Image

    model_id = config["video"]["base_model"]
    h, w = config["video"]["height"], config["video"]["width"]

    # Find first keyframe image
    chain_path = ROOT / "outputs" / "visual_thoughts" / case_id / f"{case_id}_chain.json"
    if not chain_path.exists():
        chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
    chain_data = json.loads(chain_path.read_text())
    img_path = chain_data["visual_thoughts"][0]["image_path"]
    print(f"  Baseline C: encoding first keyframe {Path(img_path).name}")

    # Load VAE
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    vae = vae.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])
    img = Image.open(img_path).convert("RGB")
    t = preprocess(img).unsqueeze(0).to(device)  # [1, 3, H, W]
    t = t.unsqueeze(2)  # [1, 3, 1, H, W] — single frame

    with torch.no_grad():
        z_raw = vae.encode(t).latent_dist.sample()  # [1, C, 1, H/8, W/8]

    # BUG FIX: Normalize raw VAE latent to match diffusion loop space.
    # Wan VAE uses per-channel mean/std (not a single scaling_factor).
    # Denoising loop operates in z_norm = (z_raw - mean) / std.
    latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1).to(device)
    latents_std  = torch.tensor(vae.config.latents_std,  dtype=torch.float32).view(1, 16, 1, 1, 1).to(device)
    z_norm = (z_raw - latents_mean) / latents_std
    print(f"  Baseline C: raw latent stats: mean={z_raw.mean():.3f}, std={z_raw.std():.3f}")
    print(f"  Baseline C: norm latent stats: mean={z_norm.mean():.3f}, std={z_norm.std():.3f}")

    del vae, latents_mean, latents_std
    torch.cuda.empty_cache()
    gc.collect()
    print(f"  Baseline C: keyframe latent shape {z_norm.shape} (normalized)")
    return z_norm.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("--mode", required=True, choices=ALL_MODES)
    parser.add_argument("--steps", type=int, default=50, help="num_inference_steps")
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Smoke test: 10 steps, 17 frames")
    parser.add_argument("--init-strength", type=float, default=0.6,
                        help="Baseline C: how much of the image to keep (0=all noise, 1=pure image)")
    parser.add_argument("--enable-pruning", action="store_true",
                        help="Phase 2: Enable CoT-guided token pruning on self-attention")
    parser.add_argument("--pruning-schedule", default="default",
                        choices=["conservative", "default", "aggressive"],
                        help="Pruning aggressiveness schedule (default: 'default')")
    args = parser.parse_args()

    # Normalize legacy alias
    if args.mode == "baseline":
        args.mode = "baseline_b"

    if args.smoke:
        args.steps = 10
        args.frames = 17

    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    video_cfg = config["video"]
    video_cfg["num_inference_steps"] = args.steps
    video_cfg["num_frames"] = args.frames

    device_str = video_cfg.get("device", "cuda:0")
    gpu_id = int(device_str.split(":")[-1]) if ":" in device_str else 0

    # ── Load pre-encoded embeddings ──
    embed_dir = ROOT / "outputs" / "text_embeds" / args.case_id

    if args.mode == "baseline_a":
        # Baseline A: short user prompt
        short_path = embed_dir / "short_prompt_embeds.pt"
        assert short_path.exists(), \
            f"Missing {short_path}. Run step_encode_texts.py {args.case_id} --encode-short first!"
        print(f"[C-{args.mode}] Loading SHORT prompt embeddings")
        prompt_embeds = torch.load(short_path, weights_only=True)
    else:
        # All other modes: concat chain prompt
        assert (embed_dir / "prompt_embeds.pt").exists(), \
            f"Run step_encode_texts.py {args.case_id} first!"
        print(f"[C-{args.mode}] Loading CONCAT chain prompt embeddings")
        prompt_embeds = torch.load(embed_dir / "prompt_embeds.pt", weights_only=True)

    neg_path = embed_dir / "negative_prompt_embeds.pt"
    negative_prompt_embeds = torch.load(neg_path, weights_only=True) if neg_path.exists() else None

    print(f"[C-{args.mode}] Case: {args.case_id}")
    print(f"[C-{args.mode}] Frames: {args.frames}, Steps: {args.steps}, Seed: {args.seed}")
    print(f"[C-{args.mode}] Device: {device_str}")

    # ── Pre-compute image latent for Baseline C ──
    image_latent = None
    if args.mode == "baseline_c":
        image_latent = _load_first_keyframe_latent(args.case_id, config, device_str)

    # ── Build pipeline (no text encoder) ──
    from diffusers import WanPipeline, UniPCMultistepScheduler
    from diffusers.utils import export_to_video

    model_id = video_cfg["base_model"]
    dtype = getattr(torch, video_cfg["torch_dtype"])
    hf_token = os.getenv("HF_TOKEN")
    mem_cfg = config["memory"]

    gpu_name = torch.cuda.get_device_properties(gpu_id).name
    print(f"[C-{args.mode}] Loading pipeline (no text encoder) -> {device_str} ({gpu_name})")

    pipe = WanPipeline.from_pretrained(
        model_id, text_encoder=None, tokenizer=None,
        torch_dtype=dtype, token=hf_token,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if mem_cfg.get("enable_cpu_offload"):
        pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    # ── Load LoRA if vchain mode ──
    if args.mode == "vchain":
        lora_path = ROOT / "outputs" / "lora_checkpoints" / f"{args.case_id}_lora"
        assert lora_path.exists(), f"LoRA not found: {lora_path}"
        lora_scale = config.get("vchain", {}).get("lora_scale", 0.3)

        pipe.load_lora_weights(str(lora_path), weight_name="pytorch_lora_weights.safetensors")
        adapter_name = list(pipe.get_list_adapters().get("transformer", []))[0]
        pipe.set_adapters([adapter_name], adapter_weights=[lora_scale])
        print(f"[C-{args.mode}] LoRA loaded (scale={lora_scale})")

    # ── Phase 2: Install CoT-guided token pruning hooks ──
    pruning_engine = None
    if args.enable_pruning:
        from src.attention_pruning import install_pruning_hooks, remove_pruning_hooks, compute_token_dimensions

        # Load importance maps
        maps_path = ROOT / "outputs" / "visual_thoughts" / args.case_id / "importance_maps.json"
        if not maps_path.exists():
            print(f"[PRUNING] WARNING: {maps_path} not found — pruning disabled")
        else:
            maps_data = json.loads(maps_path.read_text())
            print(f"[PRUNING] Loaded {len(maps_data)} importance maps")

            # Compute token dimensions from config
            tdims = compute_token_dimensions(config, args.frames)
            print(f"[PRUNING] Token grid: {tdims['num_latent_frames']}×{tdims['tokens_h']}×{tdims['tokens_w']} = {tdims['total_tokens']} tokens")

            # Install hooks on transformer (auto-detects timestep via forward pre-hook)
            pruning_engine = install_pruning_hooks(
                transformer=pipe.transformer,
                importance_maps=maps_data,
                num_frames=tdims["num_latent_frames"],
                tokens_h=tdims["tokens_h"],
                tokens_w=tdims["tokens_w"],
                schedule=args.pruning_schedule,
            )
            print(f"[PRUNING] Hooks installed — schedule={args.pruning_schedule}")

    # ── Prepare initial latents for Baseline C (variance-preserving SDEdit) ──
    latents_kwarg = {}
    if args.mode == "baseline_c" and image_latent is not None:
        import math
        h, w = video_cfg["height"], video_cfg["width"]
        vae_temporal_factor = 4
        vae_spatial_factor = 8
        num_latent_frames = (args.frames - 1) // vae_temporal_factor + 1
        latent_h = h // vae_spatial_factor
        latent_w = w // vae_spatial_factor
        num_channels = 16  # Wan VAE z_dim

        # Create noise
        generator_init = torch.Generator(device="cpu").manual_seed(args.seed)
        noise = torch.randn(1, num_channels, num_latent_frames, latent_h, latent_w,
                            generator=generator_init)

        strength = args.init_strength
        img_lat = image_latent.to(noise.dtype)
        # Ensure spatial dims match (image_latent is [1,C,1,h,w])
        if img_lat.shape[-2:] != (latent_h, latent_w):
            img_lat = torch.nn.functional.interpolate(
                img_lat.squeeze(2), size=(latent_h, latent_w), mode="bilinear"
            ).unsqueeze(2)

        # Variance-preserving blend for flow-matching SDEdit:
        # Problem: z_norm has std~0.55, noise has std~1.0. Naive blending
        # produces std~0.52, breaking the denoiser's expectation of std~1.0.
        #
        # Fix: Rescale z_norm to unit variance (preserving spatial structure),
        # then use variance-preserving interpolation:
        #   frame0 = alpha * z_unit + sqrt(1 - alpha^2) * noise
        # This ensures var(frame0) = alpha^2 + (1-alpha^2) = 1.0
        z_unit = img_lat / (img_lat.std() + 1e-8)  # rescale to ~N(0,1) scale
        alpha = strength
        beta = math.sqrt(1 - alpha ** 2)
        noise[:, :, 0:1] = alpha * z_unit + beta * noise[:, :, 0:1]

        blended_std = noise[:, :, 0:1].std().item()
        other_std = noise[:, :, 1:2].std().item()
        print(f"[C-{args.mode}] Variance-preserving SDEdit: alpha={alpha:.2f}, beta={beta:.3f}")
        print(f"[C-{args.mode}] Frame 0 std={blended_std:.3f}, other frames std={other_std:.3f}")

        latents_kwarg["latents"] = noise

    # ── Generate ──
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    print(f"[C-{args.mode}] Generating {args.frames} frames, {args.steps} steps...")

    t0 = time.time()
    output = pipe(
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        height=video_cfg["height"],
        width=video_cfg["width"],
        num_frames=args.frames,
        num_inference_steps=args.steps,
        guidance_scale=video_cfg["guidance_scale"],
        generator=generator,
        **latents_kwarg,
    )

    out_dir = ROOT / "outputs" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.case_id}_{args.mode}.mp4"
    export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])

    elapsed = time.time() - t0

    # ── Save status ──
    status_dir = ROOT / "outputs" / "eval" / args.case_id
    status_dir.mkdir(parents=True, exist_ok=True)
    status_meta = {
        "case_id": args.case_id, "stage": f"C_{args.mode}",
        "status": "completed", "mode": args.mode,
        "video_path": str(out_path),
        "num_frames": args.frames, "num_inference_steps": args.steps,
        "seed": args.seed, "elapsed_seconds": round(elapsed),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.mode == "baseline_c":
        status_meta["init_strength"] = args.init_strength

    # ── Phase 2: Remove pruning hooks and print stats ──
    if pruning_engine is not None:
        stats = remove_pruning_hooks(pruning_engine)
        print(f"[PRUNING] Stats: {stats}")
        status_meta["pruning_enabled"] = True
        status_meta["pruning_schedule"] = args.pruning_schedule
        status_meta["pruning_stats"] = stats

    # Write status JSON (after pruning stats are collected)
    (status_dir / f"stage_c_{args.mode}_done.json").write_text(json.dumps(status_meta, indent=2))

    # Validate
    import cv2
    cap = cv2.VideoCapture(str(out_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    sz = os.path.getsize(str(out_path))
    print(f"\n[C-{args.mode}] DONE in {elapsed:.0f}s")
    print(f"[C-{args.mode}] Video: {out_path}")
    print(f"[C-{args.mode}] Validated: {n} frames, {w_px}x{h_px}, {sz/1024:.1f}KB")

    if args.mode == "vchain":
        pipe.unload_lora_weights()
    del pipe
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    main()
