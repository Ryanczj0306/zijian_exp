"""Phase 2 Full-Scale Comparison: 81 frames, 50 steps.

Tests M2.2 (Spatial Pruning) and M2.3 (Sparse Keyframe Propagation)
independently and combined on a single case at production parameters.

4 Sequential Runs:
  Run 1 (Control):  Baseline B — no hooks
  Run 2 (M2.2):     Spatial pruning only — merge static tokens in self-attn
  Run 3 (M2.3):     Keyframe propagation only — reuse static output at non-keyframes
  Run 4 (Combined): M2.2 + M2.3 together

Parameters:
  Frames: 81 (21 latent frames)
  Steps:  50
  Size:   480x832
  Seed:   42

Usage:
  python scripts/phase2_fullscale.py
  python scripts/phase2_fullscale.py --case rock_feather
  python scripts/phase2_fullscale.py --schedule aggressive
  python scripts/phase2_fullscale.py --runs 1,4   # only control + combined
"""
import sys, os, gc, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
import torch
import yaml

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent

# ── Constants ─────────────────────────────────────────────────────

NUM_FRAMES = 81
NUM_STEPS = 50
HEIGHT = 480
WIDTH = 832
SEED = 42
FPS = 16

# Latent dimensions
VAE_TEMPORAL = 4
VAE_SPATIAL = 8
PATCH_SPATIAL = 2
NUM_LATENT_FRAMES = (NUM_FRAMES - 1) // VAE_TEMPORAL + 1  # = 21
TOKENS_H = HEIGHT // VAE_SPATIAL // PATCH_SPATIAL          # = 30
TOKENS_W = WIDTH // VAE_SPATIAL // PATCH_SPATIAL           # = 52
TOKENS_PER_FRAME = TOKENS_H * TOKENS_W                    # = 1560

# M2.3: Keyframe indices in latent space — every 2 latent frames for smooth propagation.
# Gap of 2 = 8 video frames = 0.5s at 16fps (vs 4 = 1s, too visible).
KEYFRAME_LATENT_INDICES = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]


# ── Importance Map Loading ──────────────────────────────────────

def make_synthetic_importance_maps(num_keyframes: int = 6) -> list[dict]:
    """Create synthetic 8x14 importance maps for testing.

    Pattern: top-left quadrant dynamic (rock/feather falling zone),
    bottom-right static (ground/sky background).
    ~35% dynamic, ~65% static.
    """
    maps = []
    for i in range(num_keyframes):
        grid = [[0] * 14 for _ in range(8)]
        top_row = max(0, 1 + i)
        bot_row = min(8, 5 + i)
        left_col = max(0, 4 - i)
        right_col = min(14, 10 + i)
        for r in range(top_row, bot_row):
            for c in range(left_col, right_col):
                if r < 8 and c < 14:
                    grid[r][c] = 1
        dynamic_count = sum(sum(row) for row in grid)
        dynamic_pct = int(100 * dynamic_count / (8 * 14))
        maps.append({
            "reasoning": f"Keyframe {i}: Dynamic region in center.",
            "grid": grid,
            "dynamic_pct": dynamic_pct,
            "entities": {},
        })
    return maps


def load_importance_maps(case_id: str) -> tuple[list[dict], str]:
    """Load real importance maps; fall back to synthetic.

    Returns (maps, source_description).
    """
    # Try real maps in several locations
    search_dirs = [case_id, f"test_{case_id}"]
    for cdir in search_dirs:
        maps_path = ROOT / "outputs" / "visual_thoughts" / cdir / "importance_maps.json"
        if maps_path.exists():
            maps_data = json.loads(maps_path.read_text())
            return maps_data, f"REAL ({maps_path})"

    # Fall back to synthetic
    maps = make_synthetic_importance_maps(num_keyframes=6)
    return maps, f"SYNTHETIC ({len(maps)} maps, ~{maps[0]['dynamic_pct']}% dynamic)"


# ── Pipeline Loading ──────────────────────────────────────────────

def load_pipeline(case_id: str):
    """Load Wan2.1-1.3B pipeline with pre-encoded Baseline B embeddings."""
    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    model_id = config["video"]["base_model"]
    dtype = getattr(torch, config["video"]["torch_dtype"])
    device_str = config["video"].get("device", "cuda:0")
    gpu_id = int(device_str.split(":")[-1]) if ":" in device_str else 0
    hf_token = os.getenv("HF_TOKEN")

    # Load embeddings (Baseline B = CoT concat chain prompt)
    embed_dir = ROOT / "outputs" / "text_embeds" / case_id
    assert embed_dir.exists(), f"Missing embeddings: {embed_dir}. Run step_encode_texts.py first!"

    prompt_embeds = torch.load(embed_dir / "prompt_embeds.pt", weights_only=True)
    neg_path = embed_dir / "negative_prompt_embeds.pt"
    negative_prompt_embeds = torch.load(neg_path, weights_only=True) if neg_path.exists() else None

    print(f"[PIPELINE] Loading Wan2.1-1.3B (no text encoder) -> {device_str}")
    print(f"[PIPELINE] Prompt embeds: {prompt_embeds.shape}")

    from diffusers import WanPipeline, UniPCMultistepScheduler
    pipe = WanPipeline.from_pretrained(
        model_id, text_encoder=None, tokenizer=None,
        torch_dtype=dtype, token=hf_token,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if config["memory"].get("enable_cpu_offload"):
        pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    num_blocks = len(list(pipe.transformer.blocks))
    print(f"[PIPELINE] Loaded: {num_blocks} transformer blocks")
    print(f"[PIPELINE] Token grid: {NUM_LATENT_FRAMES} frames x {TOKENS_H}x{TOKENS_W} = "
          f"{NUM_LATENT_FRAMES * TOKENS_PER_FRAME} total tokens")
    print(f"[PIPELINE] Full scale: {NUM_FRAMES} frames, {NUM_STEPS} steps, {HEIGHT}x{WIDTH}")

    return pipe, prompt_embeds, negative_prompt_embeds, config


# ── Single Run ────────────────────────────────────────────────────

def run_generation(
    pipe,
    prompt_embeds,
    negative_prompt_embeds,
    config,
    run_name: str,
    importance_maps: list[dict],
    enable_spatial: bool = False,
    enable_keyframe: bool = False,
    schedule: str = "default",
) -> dict:
    """Run a single generation with specified pruning configuration."""
    from diffusers.utils import export_to_video
    from src.attention_pruning import install_pruning_hooks, remove_pruning_hooks

    print(f"\n{'='*70}")
    print(f"RUN: {run_name}")
    print(f"  M2.2 Spatial Pruning:       {'ON' if enable_spatial else 'OFF'}")
    print(f"  M2.3 Keyframe Propagation:  {'ON' if enable_keyframe else 'OFF'}")
    print(f"  Schedule: {schedule}")
    print(f"  Frames: {NUM_FRAMES} ({NUM_LATENT_FRAMES} latent)")
    print(f"  Steps:  {NUM_STEPS}")
    print(f"{'='*70}")

    # Reset VRAM tracking
    torch.cuda.reset_peak_memory_stats()
    gc.collect()
    torch.cuda.empty_cache()

    # Install hooks if any pruning is enabled
    engine = None
    if enable_spatial or enable_keyframe:
        engine = install_pruning_hooks(
            transformer=pipe.transformer,
            importance_maps=importance_maps,
            num_frames=NUM_LATENT_FRAMES,
            tokens_h=TOKENS_H,
            tokens_w=TOKENS_W,
            schedule=schedule,
            enable_spatial_pruning=enable_spatial,
            enable_keyframe_prop=enable_keyframe,
            keyframe_indices=KEYFRAME_LATENT_INDICES if enable_keyframe else None,
        )
        dynamic_count = engine.dynamic_mask.sum().item()
        total_count = engine.dynamic_mask.numel()
        print(f"  Hooks installed. Dynamic: {dynamic_count}/{total_count} tokens "
              f"({100*dynamic_count/total_count:.1f}%)")
        if enable_keyframe:
            print(f"  Keyframe latent indices: {KEYFRAME_LATENT_INDICES}")

    # Generate
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    t0 = time.time()

    output = pipe(
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        height=HEIGHT,
        width=WIDTH,
        num_frames=NUM_FRAMES,
        num_inference_steps=NUM_STEPS,
        guidance_scale=config["video"]["guidance_scale"],
        generator=generator,
    )

    elapsed = time.time() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # Remove hooks and get stats
    pruning_stats = {}
    if engine is not None:
        pruning_stats = remove_pruning_hooks(engine)
        print(f"  Pruning stats: {json.dumps(pruning_stats, indent=2)}")

    # Save video
    out_dir = ROOT / "outputs" / "videos" / "phase2_fullscale"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = run_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    out_path = out_dir / f"{args.case}_{safe_name}.mp4"
    export_to_video(output.frames[0], str(out_path), fps=FPS)

    # Validate
    import cv2
    cap = cv2.VideoCapture(str(out_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    file_size_kb = os.path.getsize(str(out_path)) / 1024

    result = {
        "run_name": run_name,
        "video_path": str(out_path),
        "elapsed_seconds": round(elapsed, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "num_frames": n_frames,
        "resolution": f"{w_px}x{h_px}",
        "file_size_kb": round(file_size_kb, 1),
        "enable_spatial": enable_spatial,
        "enable_keyframe": enable_keyframe,
        "schedule": schedule,
        "pruning_stats": pruning_stats,
    }

    print(f"\n  DONE: {elapsed:.1f}s | Peak VRAM: {peak_vram_mb:.0f}MB | "
          f"File: {file_size_kb:.1f}KB | Frames: {n_frames}")
    print(f"  Video: {out_path}")

    return result


# ── Main ──────────────────────────────────────────────────────────

def main():
    global args
    parser = argparse.ArgumentParser(description="Phase 2 Full-Scale Comparison (81f / 50s)")
    parser.add_argument("--case", default="rock_feather",
                        help="Case ID (default: rock_feather)")
    parser.add_argument("--schedule", default="default",
                        choices=["conservative", "default", "aggressive"],
                        help="Pruning schedule (default: 'default')")
    parser.add_argument("--runs", default="1,2,3,4",
                        help="Comma-separated run numbers to execute (default: 1,2,3,4)")
    args = parser.parse_args()

    selected_runs = set(int(r) for r in args.runs.split(","))

    print("=" * 70)
    print("PHASE 2 FULL-SCALE COMPARISON")
    print("=" * 70)
    print(f"Case:       {args.case}")
    print(f"Frames:     {NUM_FRAMES} video -> {NUM_LATENT_FRAMES} latent")
    print(f"Steps:      {NUM_STEPS}")
    print(f"Resolution: {HEIGHT}x{WIDTH}")
    print(f"Seed:       {SEED}")
    print(f"Schedule:   {args.schedule}")
    print(f"Token grid: {NUM_LATENT_FRAMES}x{TOKENS_H}x{TOKENS_W} = {NUM_LATENT_FRAMES * TOKENS_PER_FRAME}")
    print(f"Keyframes:  latent frames {KEYFRAME_LATENT_INDICES}")
    print(f"Runs:       {sorted(selected_runs)}")
    print("=" * 70)

    # Load importance maps
    importance_maps, maps_source = load_importance_maps(args.case)
    print(f"[MAPS] {maps_source}")

    # Load pipeline (shared across all runs)
    pipe, prompt_embeds, negative_prompt_embeds, config = load_pipeline(args.case)

    results = []
    start_time = time.time()

    # ── Run 1: Control (Baseline B, no hooks) ──
    if 1 in selected_runs:
        r = run_generation(
            pipe, prompt_embeds, negative_prompt_embeds, config,
            run_name="Run1_Control",
            importance_maps=importance_maps,
            enable_spatial=False,
            enable_keyframe=False,
            schedule=args.schedule,
        )
        results.append(r)

    # ── Run 2: M2.2 Only (Spatial Pruning) ──
    if 2 in selected_runs:
        r = run_generation(
            pipe, prompt_embeds, negative_prompt_embeds, config,
            run_name="Run2_M22_Spatial",
            importance_maps=importance_maps,
            enable_spatial=True,
            enable_keyframe=False,
            schedule=args.schedule,
        )
        results.append(r)

    # ── Run 3: M2.3 Only (Keyframe Propagation) ──
    if 3 in selected_runs:
        r = run_generation(
            pipe, prompt_embeds, negative_prompt_embeds, config,
            run_name="Run3_M23_Keyframe",
            importance_maps=importance_maps,
            enable_spatial=False,
            enable_keyframe=True,
            schedule=args.schedule,
        )
        results.append(r)

    # ── Run 4: M2.2 + M2.3 Combined ──
    if 4 in selected_runs:
        r = run_generation(
            pipe, prompt_embeds, negative_prompt_embeds, config,
            run_name="Run4_M22plusM23",
            importance_maps=importance_maps,
            enable_spatial=True,
            enable_keyframe=True,
            schedule=args.schedule,
        )
        results.append(r)

    total_elapsed = time.time() - start_time

    # ── Summary ──
    print("\n")
    print("=" * 70)
    print("FULL-SCALE COMPARISON SUMMARY")
    print("=" * 70)
    print(f"Case: {args.case} | {NUM_FRAMES} frames | {NUM_STEPS} steps | Schedule: {args.schedule}")
    print(f"Maps: {maps_source}")
    print(f"Total elapsed: {total_elapsed:.0f}s ({total_elapsed/60:.1f}min)")
    print()
    print(f"{'Run':<25} {'Time(s)':<10} {'VRAM(MB)':<10} {'Size(KB)':<10} {'Tokens Saved':<15} {'Speedup':<10}")
    print("-" * 80)

    control_time = None
    for r in results:
        tokens_saved = r["pruning_stats"].get("tokens_saved_total", 0)
        kf_computed = r["pruning_stats"].get("keyframe_frames_computed", 0)
        kf_prop = r["pruning_stats"].get("keyframe_frames_propagated", 0)

        if "Control" in r["run_name"]:
            control_time = r["elapsed_seconds"]

        speedup = ""
        if control_time and control_time > 0 and "Control" not in r["run_name"]:
            ratio = control_time / r["elapsed_seconds"]
            speedup = f"{ratio:.2f}x"

        extra = ""
        if kf_prop > 0:
            extra = f" | KF:{kf_computed}c/{kf_prop}p"

        print(f"{r['run_name']:<25} {r['elapsed_seconds']:<10.1f} "
              f"{r['peak_vram_mb']:<10.0f} {r['file_size_kb']:<10.1f} "
              f"{tokens_saved:<15} {speedup:<10}{extra}")

    print("-" * 80)

    # Save results JSON
    out_dir = ROOT / "outputs" / "videos" / "phase2_fullscale"
    results_path = out_dir / f"{args.case}_fullscale_results.json"
    results_json = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(total_elapsed, 1),
        "parameters": {
            "case_id": args.case,
            "num_frames": NUM_FRAMES,
            "num_latent_frames": NUM_LATENT_FRAMES,
            "num_steps": NUM_STEPS,
            "height": HEIGHT,
            "width": WIDTH,
            "seed": SEED,
            "schedule": args.schedule,
            "keyframe_latent_indices": KEYFRAME_LATENT_INDICES,
            "token_grid": f"{NUM_LATENT_FRAMES}x{TOKENS_H}x{TOKENS_W}",
            "maps_source": maps_source,
        },
        "runs": results,
    }
    results_path.write_text(json.dumps(results_json, indent=2))
    print(f"\nResults saved to: {results_path}")

    # Cleanup
    del pipe
    torch.cuda.empty_cache()
    gc.collect()
    print(f"\n[DONE] Phase 2 full-scale comparison complete! ({total_elapsed/60:.1f} minutes)")


if __name__ == "__main__":
    main()
