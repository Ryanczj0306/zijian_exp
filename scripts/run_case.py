"""Run a complete case (Stage B + C vchain + C baseline) with pre-encoded embeddings.

Usage:
  python run_case.py rock_feather --smoke     # Quick test: 20 train, 10 infer, 17 frames
  python run_case.py rock_feather             # Full: 500 train, 50 infer, 81 frames

Requires: step_encode_texts.py (or _encode_keyframes.py) was run first.
Logs to: outputs/eval/<case_id>/run_log.txt
"""
import sys, os, gc, json, time, random, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
import torch
import yaml

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent

def log(msg):
    print(msg, flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-vchain", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--baselines", default="b",
                        help="Which baselines to run: 'a,b,c' or 'all'. Default: 'b' (dense prompt)")
    parser.add_argument("--init-strength", type=float, default=0.6,
                        help="Baseline C: image init strength (0=noise, 1=image)")
    parser.add_argument("--enable-pruning", action="store_true",
                        help="Phase 2: Enable CoT-guided token pruning on self-attention")
    parser.add_argument("--pruning-schedule", default="default",
                        choices=["conservative", "default", "aggressive"],
                        help="Pruning aggressiveness schedule (default: 'default')")
    args = parser.parse_args()

    train_steps = 20 if args.smoke else 500
    infer_steps = 10 if args.smoke else 50
    num_frames = 17 if args.smoke else 81

    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    video_cfg = config["video"]
    vchain_cfg = config["vchain"]
    model_id = video_cfg["base_model"]
    device = video_cfg.get("device", "cuda:0")
    gpu_id = int(device.split(":")[-1]) if ":" in device else 0
    h, w = video_cfg["height"], video_cfg["width"]
    dtype = getattr(torch, video_cfg["torch_dtype"])
    hf_token = os.getenv("HF_TOKEN")

    embed_dir = ROOT / "outputs" / "text_embeds" / args.case_id
    status_dir = ROOT / "outputs" / "eval" / args.case_id
    status_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "case_id": args.case_id, "seed": args.seed,
        "train_steps": train_steps, "infer_steps": infer_steps,
        "num_frames": num_frames, "device": device,
        "smoke": args.smoke,
    }

    log(f"{'='*60}")
    log(f"Case: {args.case_id} ({'SMOKE' if args.smoke else 'FULL'})")
    log(f"Train: {train_steps}, Infer: {infer_steps}, Frames: {num_frames}")
    log(f"Device: {device}, Seed: {args.seed}")
    log(f"{'='*60}")

    # ═══════════════════════════════════════════════════════════
    # STAGE B: LoRA Training
    # ═══════════════════════════════════════════════════════════
    if not args.skip_train:
        log("\n[STAGE B] LoRA Training...")
        t0 = time.time()

        # Load pre-encoded text embeddings
        text_embeds_cache = torch.load(embed_dir / "keyframe_embeds.pt", weights_only=True)
        log(f"  Loaded {len(text_embeds_cache)} pre-encoded keyframe embeddings")

        # Load chain for image paths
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

        # Pre-cache latents
        from diffusers import AutoencoderKLWan
        from torchvision import transforms
        from PIL import Image

        log(f"  Loading VAE -> {device}...")
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        vae = vae.to(device).eval()
        preprocess = transforms.Compose([
            transforms.Resize((h, w)), transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        # BUG FIX: Normalize raw VAE latents to match diffusion loop space.
        # Wan VAE uses per-channel mean/std instead of a single scaling_factor.
        # The denoising loop operates in z_norm = (z_raw - mean) / std space.
        latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1).to(device)
        latents_std  = torch.tensor(vae.config.latents_std,  dtype=torch.float32).view(1, 16, 1, 1, 1).to(device)
        log(f"  VAE normalization: mean range [{latents_mean.min():.3f}, {latents_mean.max():.3f}], "
            f"std range [{latents_std.min():.3f}, {latents_std.max():.3f}]")

        latent_list = []
        for vt in chain.visual_thoughts:
            img = Image.open(vt.image_path).convert("RGB")
            t = preprocess(img).unsqueeze(0).to(device).unsqueeze(2)
            with torch.no_grad():
                z_raw = vae.encode(t).latent_dist.sample()
                z_norm = (z_raw - latents_mean) / latents_std  # Normalize to diffusion space
            latent_list.append(z_norm.squeeze(0).cpu())
        del vae, latents_mean, latents_std; torch.cuda.empty_cache(); gc.collect()
        log(f"  {len(latent_list)} latents cached (normalized), VAE freed")

        # Load transformer + LoRA
        from diffusers import WanTransformer3DModel
        from peft import LoraConfig, get_peft_model
        from tqdm import tqdm

        log(f"  Loading transformer -> {device}...")
        transformer = WanTransformer3DModel.from_pretrained(
            model_id, subfolder="transformer", torch_dtype=torch.float16, low_cpu_mem_usage=True)
        transformer = transformer.to(device)
        if vchain_cfg.get("gradient_checkpointing", True):
            transformer.enable_gradient_checkpointing()

        lora_cfg = LoraConfig(r=vchain_cfg["lora_rank"], lora_alpha=vchain_cfg["lora_alpha"],
                              target_modules=["to_q","to_k","to_v","to_out.0"], lora_dropout=0.0)
        transformer = get_peft_model(transformer, lora_cfg)
        transformer.print_trainable_parameters()

        optimizer = torch.optim.AdamW(transformer.parameters(), lr=vchain_cfg["learning_rate"])
        transformer.train()
        running_loss = 0.0
        log_every = vchain_cfg.get("log_every", 10)

        # BUG FIX: Correct flow-matching training to match Wan2.1 conventions.
        #
        # Wan convention (verified from diffusers source):
        #   sigma ∈ (0, 1) = noise level
        #   x_t = (1 - sigma) * x_data + sigma * noise
        #   At sigma=0: x_t = x_data (clean)  → timestep = 0
        #   At sigma=1: x_t = noise (pure)    → timestep = 1000
        #   velocity target: v = noise - data (direction of forward diffusion)
        #   timestep passed to transformer: sigma * 1000 (range [0, 1000])
        #
        # Previous bugs:
        #   1. timestep was in (0,1) but transformer expects (0,1000)
        #   2. formula direction was reversed (t*data + (1-t)*noise)
        #   3. v_target was data-noise instead of noise-data

        pbar = tqdm(range(1, train_steps+1), desc="  LoRA", unit="step")
        for step in pbar:
            idx = random.randint(0, len(latent_list)-1)
            x_data = latent_list[idx].unsqueeze(0).to(device, dtype=torch.float16)
            text_emb = text_embeds_cache[idx].to(device, dtype=torch.float16)
            noise = torch.randn_like(x_data)

            # Sample sigma ∈ (0, 1) via logit-normal (centered around 0.5)
            sigma = torch.sigmoid(torch.randn(1, device=device, dtype=torch.float16))

            # Interpolate: x_t = (1-sigma)*data + sigma*noise
            xt = (1 - sigma) * x_data + sigma * noise

            # Velocity target: direction from data toward noise
            v_target = noise - x_data

            # Timestep for transformer: sigma * 1000 to match inference range
            t_model = (sigma * 1000).expand(1)

            v_pred = transformer(hidden_states=xt, timestep=t_model,
                                 encoder_hidden_states=text_emb, return_dict=False)[0]
            loss = torch.nn.functional.mse_loss(v_pred, v_target)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            running_loss += loss.item()
            if step % log_every == 0:
                pbar.set_postfix(loss=f"{running_loss/log_every:.4f}")
                running_loss = 0.0
        pbar.close()

        # Save checkpoint
        out_dir = ROOT / "outputs" / "lora_checkpoints" / f"{args.case_id}_lora"
        out_dir.mkdir(parents=True, exist_ok=True)
        transformer.save_pretrained(out_dir)
        from safetensors.torch import save_file
        peft_sd = {k:v for k,v in transformer.state_dict().items() if "lora_" in k}
        diffusers_sd = {}
        for k,v in peft_sd.items():
            nk = k.replace("base_model.model.","transformer.")
            nk = re.sub(r"(\.lora_[AB])\.[^.]+(?:\.[^.]+)*\.(weight)", r"\1.\2", nk)
            diffusers_sd[nk] = v
        save_file(diffusers_sd, str(out_dir / "pytorch_lora_weights.safetensors"))

        del transformer, optimizer, text_embeds_cache, latent_list
        torch.cuda.empty_cache(); gc.collect()

        result["stage_b_time"] = round(time.time() - t0)
        result["stage_b_status"] = "completed"
        result["lora_keys"] = len(diffusers_sd)
        log(f"\n[STAGE B] DONE in {result['stage_b_time']}s, {len(diffusers_sd)} LoRA keys")

        (status_dir / "stage_b_done.json").write_text(json.dumps(result, indent=2))

    # ═══════════════════════════════════════════════════════════
    # STAGE C: Video Generation (VChain + Baselines)
    # ═══════════════════════════════════════════════════════════
    from diffusers import WanPipeline, UniPCMultistepScheduler
    from diffusers.utils import export_to_video

    # Load embeddings
    concat_prompt_embeds = torch.load(embed_dir / "prompt_embeds.pt", weights_only=True)
    neg_embeds = torch.load(embed_dir / "negative_prompt_embeds.pt", weights_only=True)

    short_prompt_embeds = None
    short_path = embed_dir / "short_prompt_embeds.pt"
    if short_path.exists():
        short_prompt_embeds = torch.load(short_path, weights_only=True)

    # Determine which baselines to run
    baseline_list = []
    if args.baselines == "all":
        baseline_list = ["a", "b", "c"]
    else:
        baseline_list = [x.strip() for x in args.baselines.split(",")]

    # Pre-compute image latent for baseline_c
    image_latent = None
    if "c" in baseline_list and not args.skip_baseline:
        log("  Pre-computing image latent for Baseline C...")
        from diffusers import AutoencoderKLWan
        from torchvision import transforms
        from PIL import Image

        chain_path = ROOT / "outputs" / "visual_thoughts" / args.case_id / f"{args.case_id}_chain.json"
        if not chain_path.exists():
            chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
        chain_data_c = json.loads(chain_path.read_text())
        img_path = chain_data_c["visual_thoughts"][0]["image_path"]

        vae_c = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        vae_c = vae_c.to(device).eval()
        preprocess = transforms.Compose([
            transforms.Resize((h, w)), transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        img_t = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device).unsqueeze(2)
        with torch.no_grad():
            z_raw = vae_c.encode(img_t).latent_dist.sample()
        # BUG FIX: Normalize to diffusion loop space
        latents_mean_c = torch.tensor(vae_c.config.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1).to(device)
        latents_std_c  = torch.tensor(vae_c.config.latents_std,  dtype=torch.float32).view(1, 16, 1, 1, 1).to(device)
        image_latent = ((z_raw - latents_mean_c) / latents_std_c).cpu()
        del vae_c, latents_mean_c, latents_std_c; torch.cuda.empty_cache(); gc.collect()
        log(f"  Image latent cached (normalized): {image_latent.shape}")

    # Build mode list
    modes = []
    if not args.skip_vchain:
        modes.append("vchain")
    if not args.skip_baseline:
        for bl in baseline_list:
            modes.append(f"baseline_{bl}")

    for mode in modes:
        # Select prompt embeddings based on mode
        if mode == "baseline_a":
            if short_prompt_embeds is None:
                log(f"\n[STAGE C - {mode.upper()}] SKIPPED: short_prompt_embeds.pt not found")
                continue
            prompt_embeds = short_prompt_embeds
        else:
            prompt_embeds = concat_prompt_embeds

        log(f"\n[STAGE C - {mode.upper()}] Loading pipeline...")
        t0 = time.time()

        pipe = WanPipeline.from_pretrained(
            model_id, text_encoder=None, tokenizer=None,
            torch_dtype=dtype, token=hf_token)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        if config["memory"].get("enable_cpu_offload"):
            pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()

        if mode == "vchain":
            lora_path = ROOT / "outputs" / "lora_checkpoints" / f"{args.case_id}_lora"
            lora_scale = vchain_cfg.get("lora_scale", 0.3)
            pipe.load_lora_weights(str(lora_path), weight_name="pytorch_lora_weights.safetensors")
            adapter_name = list(pipe.get_list_adapters().get("transformer", []))[0]
            pipe.set_adapters([adapter_name], adapter_weights=[lora_scale])
            log(f"  LoRA loaded (scale={lora_scale})")

        # Phase 2: Install CoT-guided token pruning hooks
        pruning_engine = None
        if args.enable_pruning:
            from src.attention_pruning import install_pruning_hooks, remove_pruning_hooks, compute_token_dimensions

            maps_path = ROOT / "outputs" / "visual_thoughts" / args.case_id / "importance_maps.json"
            if not maps_path.exists():
                log(f"  [PRUNING] WARNING: {maps_path} not found — pruning disabled for {mode}")
            else:
                maps_data = json.loads(maps_path.read_text())
                tdims = compute_token_dimensions(config, num_frames)
                pruning_engine = install_pruning_hooks(
                    transformer=pipe.transformer,
                    importance_maps=maps_data,
                    num_frames=tdims["num_latent_frames"],
                    tokens_h=tdims["tokens_h"],
                    tokens_w=tdims["tokens_w"],
                    schedule=args.pruning_schedule,
                )
                log(f"  [PRUNING] Hooks installed — schedule={args.pruning_schedule}, "
                    f"grid={tdims['num_latent_frames']}×{tdims['tokens_h']}×{tdims['tokens_w']}")

        # Prepare latents for Baseline C (variance-preserving SDEdit)
        latents_kwarg = {}
        if mode == "baseline_c" and image_latent is not None:
            import math
            vae_temporal_factor = 4
            vae_spatial_factor = 8
            num_latent_frames = (num_frames - 1) // vae_temporal_factor + 1
            latent_h = h // vae_spatial_factor
            latent_w = w // vae_spatial_factor

            gen_init = torch.Generator(device="cpu").manual_seed(args.seed)
            noise = torch.randn(1, 16, num_latent_frames, latent_h, latent_w, generator=gen_init)
            strength = args.init_strength

            img_lat = image_latent.to(noise.dtype)
            if img_lat.shape[-2:] != (latent_h, latent_w):
                img_lat = torch.nn.functional.interpolate(
                    img_lat.squeeze(2), size=(latent_h, latent_w), mode="bilinear"
                ).unsqueeze(2)

            # Variance-preserving blend: rescale image to unit variance,
            # then interpolate to maintain total variance ~ 1.0
            z_unit = img_lat / (img_lat.std() + 1e-8)
            alpha = strength
            beta = math.sqrt(1 - alpha ** 2)
            noise[:, :, 0:1] = alpha * z_unit + beta * noise[:, :, 0:1]

            log(f"  VP-SDEdit: alpha={alpha:.2f}, beta={beta:.3f}, "
                f"frame0_std={noise[:,:,0:1].std():.3f}")

            latents_kwarg["latents"] = noise

        log(f"  Generating {num_frames} frames, {infer_steps} steps...")
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        output = pipe(
            prompt_embeds=prompt_embeds, negative_prompt_embeds=neg_embeds,
            height=h, width=w, num_frames=num_frames,
            num_inference_steps=infer_steps,
            guidance_scale=video_cfg["guidance_scale"],
            generator=generator,
            **latents_kwarg,
        )

        out_dir = ROOT / "outputs" / "videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{args.case_id}_{mode}.mp4"
        export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])

        elapsed = round(time.time() - t0)
        sz = os.path.getsize(str(out_path))
        log(f"  SAVED: {out_path} ({sz/1024:.1f}KB, {elapsed}s)")

        result[f"stage_c_{mode}_time"] = elapsed
        result[f"stage_c_{mode}_status"] = "completed"
        result[f"stage_c_{mode}_path"] = str(out_path)
        result[f"stage_c_{mode}_size_kb"] = round(sz/1024, 1)

        # Phase 2: Remove pruning hooks (before writing status JSON)
        if pruning_engine is not None:
            prune_stats = remove_pruning_hooks(pruning_engine)
            log(f"  [PRUNING] Stats: {prune_stats}")
            result[f"stage_c_{mode}_pruning"] = prune_stats

        (status_dir / f"stage_c_{mode}_done.json").write_text(json.dumps(result, indent=2))

        if mode == "vchain":
            pipe.unload_lora_weights()
        del pipe; torch.cuda.empty_cache(); gc.collect()

    # Final result
    result["status"] = "completed"
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (status_dir / "case_result.json").write_text(json.dumps(result, indent=2))

    log(f"\n{'='*60}")
    log(f"CASE {args.case_id} COMPLETE")
    log(f"  Stage B: {result.get('stage_b_time','skipped')}s")
    log(f"  VChain:  {result.get('stage_c_vchain_time','skipped')}s")
    for bl in baseline_list:
        bkey = f"baseline_{bl}"
        log(f"  {bkey}: {result.get(f'stage_c_{bkey}_time','skipped')}s")
    log(f"{'='*60}")

if __name__ == "__main__":
    main()
