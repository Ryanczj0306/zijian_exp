"""
Master Experiment Script: VChain vs Baseline Comparison
=======================================================
Runs the full Phase 1 M1.5 experiment:
  - 5 physics/causal test cases
  - Each: Stage A (Gemini CoT) → Stage B (LoRA) → Stage C (VChain video) + Baseline
  - Frame extraction, evaluation, and final report

Hardware: RTX 4060 (cuda:0, 8GB VRAM)
Estimated time: ~10-12 hours for all 5 cases
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import gc
import json
import hashlib
import time
import shutil
import traceback
from datetime import datetime
from pathlib import Path

import torch
import yaml

ROOT = Path(os.path.dirname(__file__)).parent

# ══════════════════════════════════════════════════════════════════════
# Test Cases
# ══════════════════════════════════════════════════════════════════════

TEST_CASES = [
    {
        "id": "rock_feather",
        "prompt": "A rock and a feather falling from the sky",
        "physics": "Rock falls faster due to higher density, feather drifts slowly due to air resistance",
        "existing_chain": "outputs/visual_thoughts/vchain_test/vchain_test_chain.json",
        "existing_lora": None,  # Will retrain on cuda:0
    },
    {
        "id": "ice_melting",
        "prompt": "An ice cube melting on a hot metal surface",
        "physics": "Ice gradually shrinks, water puddle forms and spreads, steam may rise",
    },
    {
        "id": "ball_bounce",
        "prompt": "A rubber ball bouncing down a staircase",
        "physics": "Ball hits each step, bounces lower each time due to energy loss, trajectory follows parabolic arcs",
    },
    {
        "id": "candle_wind",
        "prompt": "A candle flame being blown out by a gust of wind",
        "physics": "Flame flickers, stretches sideways, then extinguishes; smoke trail rises afterward",
    },
    {
        "id": "domino_chain",
        "prompt": "A chain of dominoes falling one after another",
        "physics": "Sequential toppling from first to last, each domino pushes the next, wave-like propagation",
    },
]

# Fixed seeds for reproducibility
SEEDS = [42, 123, 456, 789, 1024]

# Frames to extract for comparison
EXTRACT_FRAMES = [0, 16, 32, 48, 64, 80]


def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def save_config_snapshot(out_dir: Path):
    """Save config snapshot for reproducibility."""
    shutil.copy(ROOT / "config.yaml", out_dir / "config_snapshot.yaml")


def get_code_hash():
    """Get hash of key source files for version tracking."""
    files = [
        "src/wan_generator.py",
        "src/condition_adapter.py",
        "src/llm_planner.py",
        "src/schemas.py",
        "config.yaml",
    ]
    hasher = hashlib.sha256()
    for f in files:
        p = ROOT / f
        if p.exists():
            hasher.update(p.read_bytes())
    return hasher.hexdigest()[:12]


# ══════════════════════════════════════════════════════════════════════
# Stage A: Visual Thought Reasoning (Gemini)
# ══════════════════════════════════════════════════════════════════════

def run_stage_a(case: dict, config: dict) -> "ChainOfThoughts":
    """Run Stage A or load existing chain data."""
    from src.schemas import ChainOfThoughts, VisualThought

    case_id = case["id"]

    # Check for existing chain data
    existing = case.get("existing_chain")
    if existing and Path(ROOT / existing).exists():
        print(f"  [A] Loading existing chain from {existing}")
        chain_data = json.loads((ROOT / existing).read_text())
        return ChainOfThoughts(
            user_prompt=chain_data["user_prompt"],
            consequences=chain_data["consequences"],
            visual_thoughts=[VisualThought(**vt) for vt in chain_data["visual_thoughts"]],
            concat_prompt=chain_data["concat_prompt"],
        )

    # Run fresh Stage A
    print(f"  [A] Running Gemini CoT reasoning for: {case['prompt']}")
    from src.llm_planner import reason_visual_thoughts

    chain = reason_visual_thoughts(
        user_prompt=case["prompt"],
        config=config,
        name=case_id,
    )
    print(f"  [A] Done: {len(chain.visual_thoughts)} keyframes")
    return chain


# ══════════════════════════════════════════════════════════════════════
# Stage B: LoRA Training
# ══════════════════════════════════════════════════════════════════════

def run_stage_b(chain, case: dict, config: dict) -> Path:
    """Run Stage B: Sparse Inference-Time LoRA Tuning."""
    from src.condition_adapter import sparse_tune

    case_id = case["id"]
    lora_name = f"{case_id}_lora"

    print(f"  [B] Training LoRA for: {case_id}")
    t0 = time.time()

    # Use "all" attention targets for better coverage
    config_copy = json.loads(json.dumps(config))  # deep copy
    config_copy["vchain"]["lora_target"] = "all"
    config_copy["vchain"]["train_steps"] = 500

    lora_path = sparse_tune(chain, config=config_copy, name=lora_name)

    elapsed = time.time() - t0
    print(f"  [B] Done in {elapsed:.0f}s: {lora_path}")
    return lora_path


# ══════════════════════════════════════════════════════════════════════
# Stage C: Video Generation
# ══════════════════════════════════════════════════════════════════════

def run_stage_c_vchain(chain, lora_path: Path, case: dict, config: dict, seed: int) -> Path:
    """Generate VChain+LoRA video."""
    from src.wan_generator import generate_with_lora

    case_id = case["id"]
    output_name = f"{case_id}_vchain"

    print(f"  [C-VChain] Generating video with LoRA (seed={seed})...")
    t0 = time.time()

    video_path = generate_with_lora(
        chain, lora_path, config=config,
        output_name=output_name,
        seed=seed,
        lora_scale=config.get("vchain", {}).get("lora_scale", 0.3),
    )

    elapsed = time.time() - t0
    print(f"  [C-VChain] Done in {elapsed:.0f}s: {video_path}")
    return video_path


def run_baseline(prompt: str, case: dict, config: dict, seed: int) -> Path:
    """Generate baseline video (no LoRA)."""
    from src.wan_generator import generate

    case_id = case["id"]
    print(f"  [Baseline] Generating video without LoRA (seed={seed})...")
    t0 = time.time()

    video_path = generate(
        prompt=prompt,
        config=config,
        num_frames=config["video"]["num_frames"],
        seed=seed,
    )

    # Rename to case-specific name
    final_path = video_path.parent / f"{case_id}_baseline.mp4"
    if final_path.exists():
        final_path.unlink()
    shutil.move(str(video_path), str(final_path))

    elapsed = time.time() - t0
    print(f"  [Baseline] Done in {elapsed:.0f}s: {final_path}")
    return final_path


# ══════════════════════════════════════════════════════════════════════
# Frame Extraction
# ══════════════════════════════════════════════════════════════════════

def extract_frames(video_path: Path, out_dir: Path, frame_indices: list[int]):
    """Extract specific frames from a video as PNG images."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for idx in frame_indices:
        if idx >= total_frames:
            print(f"    Warning: frame {idx} >= total {total_frames}, skipping")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            out_path = out_dir / f"frame_{idx:04d}.png"
            cv2.imwrite(str(out_path), frame)

    cap.release()
    print(f"    Extracted {len(frame_indices)} frames to {out_dir}")


def create_side_by_side(vchain_dir: Path, baseline_dir: Path, out_dir: Path, frame_indices: list[int]):
    """Create side-by-side comparison images."""
    import cv2
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)

    for idx in frame_indices:
        vchain_path = vchain_dir / f"frame_{idx:04d}.png"
        baseline_path = baseline_dir / f"frame_{idx:04d}.png"

        if not vchain_path.exists() or not baseline_path.exists():
            continue

        v_img = cv2.imread(str(vchain_path))
        b_img = cv2.imread(str(baseline_path))

        # Add labels
        h, w = v_img.shape[:2]
        label_h = 40
        canvas = np.zeros((h + label_h, w * 2 + 20, 3), dtype=np.uint8)

        # Labels
        cv2.putText(canvas, "VChain+LoRA", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(canvas, "Baseline", (w + 30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 128, 255), 2)

        # Images
        canvas[label_h:label_h+h, 0:w] = v_img
        canvas[label_h:label_h+h, w+20:w*2+20] = b_img

        out_path = out_dir / f"compare_frame_{idx:04d}.png"
        cv2.imwrite(str(out_path), canvas)

    print(f"    Side-by-side comparisons saved to {out_dir}")


# ══════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════

def evaluate_video(video_path: Path, case: dict) -> dict:
    """Basic automated video quality metrics."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return {"error": "No frames decoded", "total_frames": 0}

    frames_np = np.array(frames, dtype=np.float32)

    # 1. Blank frame detection (mean intensity < 10)
    mean_per_frame = frames_np.mean(axis=(1, 2, 3))
    blank_frames = int((mean_per_frame < 10).sum())

    # 2. Temporal consistency (mean absolute frame difference)
    if len(frames_np) > 1:
        diffs = np.abs(frames_np[1:] - frames_np[:-1])
        temporal_diff_mean = float(diffs.mean())
        temporal_diff_std = float(diffs.std())
        # Large sudden jumps
        frame_diffs = diffs.mean(axis=(1, 2, 3))
        jump_threshold = frame_diffs.mean() + 3 * frame_diffs.std()
        temporal_jumps = int((frame_diffs > jump_threshold).sum())
    else:
        temporal_diff_mean = 0
        temporal_diff_std = 0
        temporal_jumps = 0

    # 3. Overall brightness and contrast
    overall_mean = float(frames_np.mean())
    overall_std = float(frames_np.std())

    # 4. Flickering (std of per-frame means)
    flicker_score = float(mean_per_frame.std())

    return {
        "total_frames": len(frames),
        "blank_frames": blank_frames,
        "temporal_diff_mean": round(temporal_diff_mean, 2),
        "temporal_diff_std": round(temporal_diff_std, 2),
        "temporal_jumps": temporal_jumps,
        "overall_brightness": round(overall_mean, 2),
        "overall_contrast": round(overall_std, 2),
        "flicker_score": round(flicker_score, 2),
    }


# ══════════════════════════════════════════════════════════════════════
# Report Generation
# ══════════════════════════════════════════════════════════════════════

def generate_report(results: list[dict], run_meta: dict):
    """Generate the final markdown report."""
    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# Phase 1 M1.5 Report: VChain vs Baseline Comparison")
    lines.append(f"\n**Generated**: {run_meta['timestamp']}")
    lines.append(f"**Code Hash**: {run_meta['code_hash']}")
    lines.append(f"**Hardware**: {run_meta['gpu_name']} ({run_meta['gpu_mem']})")
    lines.append(f"**Total Runtime**: {run_meta.get('total_runtime', 'N/A')}")
    lines.append("")

    # Experiment setup
    lines.append("## Experiment Setup")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| Model | Wan2.1-T2V-1.3B-Diffusers |")
    lines.append(f"| Resolution | 480 x 832 |")
    lines.append(f"| Frames | 81 |")
    lines.append(f"| FPS | 16 |")
    lines.append(f"| Inference Steps | 50 |")
    lines.append(f"| Guidance Scale | 5.0 |")
    lines.append(f"| LoRA Rank | 16 |")
    lines.append(f"| LoRA Scale | 0.3 |")
    lines.append(f"| LoRA Training Steps | 500 |")
    lines.append(f"| LoRA Target | all (attn1 + attn2) |")
    lines.append(f"| Device | cuda:0 (RTX 4060 8GB) |")
    lines.append("")

    lines.append("### Key Technical Fixes Applied")
    lines.append("1. **Text encoding**: `_encode_prompt()` matches WanPipeline._get_t5_prompt_embeds exactly (attention_mask + seq_lens truncation + zero-padding + prompt_clean)")
    lines.append("2. **LoRA key format**: Regex strips peft adapter name for diffusers compatibility")
    lines.append("3. **LoRA loading**: `weight_name='pytorch_lora_weights.safetensors'` to avoid peft format conflicts")
    lines.append("")

    # Per-case results
    lines.append("## Per-Case Results")
    lines.append("")

    vchain_wins = 0
    baseline_wins = 0
    ties = 0
    completed_cases = 0

    for r in results:
        case_id = r["case_id"]
        status = r.get("status", "unknown")
        lines.append(f"### Case: {case_id}")
        lines.append(f"- **Prompt**: {r.get('prompt', 'N/A')}")
        lines.append(f"- **Expected Physics**: {r.get('physics', 'N/A')}")
        lines.append(f"- **Status**: {status}")
        lines.append("")

        if status == "completed":
            completed_cases += 1

            v_eval = r.get("vchain_eval", {})
            b_eval = r.get("baseline_eval", {})

            lines.append("| Metric | VChain+LoRA | Baseline |")
            lines.append("|--------|-------------|----------|")
            for k in ["total_frames", "blank_frames", "temporal_diff_mean",
                       "temporal_jumps", "flicker_score", "overall_brightness", "overall_contrast"]:
                vv = v_eval.get(k, "N/A")
                bv = b_eval.get(k, "N/A")
                lines.append(f"| {k} | {vv} | {bv} |")
            lines.append("")

            # Auto-comparison heuristic
            v_quality = (v_eval.get("blank_frames", 99) == 0 and
                        v_eval.get("temporal_jumps", 99) < 3 and
                        v_eval.get("flicker_score", 99) < 5)
            b_quality = (b_eval.get("blank_frames", 99) == 0 and
                        b_eval.get("temporal_jumps", 99) < 3 and
                        b_eval.get("flicker_score", 99) < 5)

            # Lower temporal diff typically means smoother
            v_smooth = v_eval.get("temporal_diff_mean", 999)
            b_smooth = b_eval.get("temporal_diff_mean", 999)

            if v_smooth < b_smooth * 0.9:
                winner = "VChain"
                vchain_wins += 1
            elif b_smooth < v_smooth * 0.9:
                winner = "Baseline"
                baseline_wins += 1
            else:
                winner = "Tie"
                ties += 1

            lines.append(f"**Auto-comparison winner**: {winner}")
            lines.append(f"- VChain temporal smoothness: {v_smooth:.2f}")
            lines.append(f"- Baseline temporal smoothness: {b_smooth:.2f}")
            lines.append("")

            # Timing
            lines.append(f"**Timing**: LoRA train {r.get('lora_time', 'N/A')}s | "
                         f"VChain gen {r.get('vchain_time', 'N/A')}s | "
                         f"Baseline gen {r.get('baseline_time', 'N/A')}s")
            lines.append("")

        elif status == "failed":
            lines.append(f"**Error**: {r.get('error', 'Unknown')}")
            lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- **Completed cases**: {completed_cases} / {len(results)}")
    lines.append(f"- **VChain wins**: {vchain_wins}")
    lines.append(f"- **Baseline wins**: {baseline_wins}")
    lines.append(f"- **Ties**: {ties}")
    lines.append("")

    if completed_cases > 0:
        vchain_rate = vchain_wins / completed_cases * 100
        lines.append(f"**VChain advantage rate**: {vchain_rate:.0f}%")
        lines.append("")

        if vchain_wins > baseline_wins:
            lines.append("> **Conclusion**: VChain sparse inference-time tuning shows improvement over vanilla T2V baseline on physics/causal reasoning tasks.")
        elif baseline_wins > vchain_wins:
            lines.append("> **Conclusion**: Baseline outperforms VChain in this experiment. Further investigation needed (LoRA scale, training steps, keyframe quality).")
        else:
            lines.append("> **Conclusion**: Results are mixed. VChain and baseline perform comparably on automated metrics. Human evaluation recommended.")

    lines.append("")
    lines.append("## Failure Analysis")
    lines.append("")
    failed = [r for r in results if r.get("status") == "failed"]
    if failed:
        for r in failed:
            lines.append(f"- **{r['case_id']}**: {r.get('error', 'Unknown')}")
    else:
        lines.append("No failures.")
    lines.append("")

    lines.append("## Next Steps")
    lines.append("")
    lines.append("1. **Human evaluation**: Review extracted frames and side-by-side comparisons in `outputs/eval/`")
    lines.append("2. **VBench evaluation**: Run automated temporal consistency + physics metrics")
    lines.append("3. **Phase 2**: If VChain shows consistent improvement, proceed to VideoDirectorGPT fusion")
    lines.append("4. **Scale up**: Test with larger models (Wan2.1-14B) on A100/H100 for better base quality")
    lines.append("")

    report_path = report_dir / "phase1_m15_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Report] Saved: {report_path}")
    return report_path


# ══════════════════════════════════════════════════════════════════════
# Main Execution
# ══════════════════════════════════════════════════════════════════════

def run_single_case(case: dict, config: dict, seed: int) -> dict:
    """Run a complete VChain vs Baseline comparison for one case."""
    case_id = case["id"]
    result = {
        "case_id": case_id,
        "prompt": case["prompt"],
        "physics": case.get("physics", ""),
        "seed": seed,
    }

    try:
        # Stage A
        print(f"\n{'='*60}")
        print(f"  CASE: {case_id} — Stage A")
        print(f"{'='*60}")
        chain = run_stage_a(case, config)
        result["concat_prompt"] = chain.concat_prompt
        result["num_keyframes"] = len(chain.visual_thoughts)

        # Stage B
        print(f"\n{'='*60}")
        print(f"  CASE: {case_id} — Stage B (LoRA Training)")
        print(f"{'='*60}")
        t0 = time.time()
        lora_path = run_stage_b(chain, case, config)
        result["lora_time"] = round(time.time() - t0)
        result["lora_path"] = str(lora_path)

        # Force cleanup between stages
        gc.collect()
        torch.cuda.empty_cache()

        # Stage C: VChain video
        print(f"\n{'='*60}")
        print(f"  CASE: {case_id} — Stage C (VChain Video)")
        print(f"{'='*60}")
        t0 = time.time()
        vchain_path = run_stage_c_vchain(chain, lora_path, case, config, seed)
        result["vchain_time"] = round(time.time() - t0)
        result["vchain_path"] = str(vchain_path)

        # Force cleanup
        gc.collect()
        torch.cuda.empty_cache()

        # Baseline video
        print(f"\n{'='*60}")
        print(f"  CASE: {case_id} — Baseline Video")
        print(f"{'='*60}")
        t0 = time.time()
        baseline_path = run_baseline(chain.concat_prompt, case, config, seed)
        result["baseline_time"] = round(time.time() - t0)
        result["baseline_path"] = str(baseline_path)

        # Force cleanup
        gc.collect()
        torch.cuda.empty_cache()

        # Evaluate
        print(f"\n  [Eval] Evaluating videos...")
        result["vchain_eval"] = evaluate_video(vchain_path, case)
        result["baseline_eval"] = evaluate_video(baseline_path, case)

        # Extract frames
        eval_dir = ROOT / "outputs" / "eval"
        vchain_frames_dir = eval_dir / "frames" / f"{case_id}_vchain"
        baseline_frames_dir = eval_dir / "frames" / f"{case_id}_baseline"
        compare_dir = eval_dir / "compare" / case_id

        extract_frames(vchain_path, vchain_frames_dir, EXTRACT_FRAMES)
        extract_frames(baseline_path, baseline_frames_dir, EXTRACT_FRAMES)
        create_side_by_side(vchain_frames_dir, baseline_frames_dir, compare_dir, EXTRACT_FRAMES)

        result["status"] = "completed"

    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {str(e)}"
        traceback.print_exc()

    return result


def main():
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("=" * 70)
    print("  VChain vs Baseline: Full Experiment Run")
    print(f"  Started: {timestamp}")
    print(f"  Device: cuda:0 (RTX 4060)")
    print(f"  Cases: {len(TEST_CASES)}")
    print("=" * 70)

    config = load_config()

    # Verify device
    assert config["video"]["device"] == "cuda:0", f"Expected cuda:0, got {config['video']['device']}"
    gpu_name = torch.cuda.get_device_properties(0).name
    gpu_mem = f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB"
    print(f"  GPU: {gpu_name} ({gpu_mem})")

    # Run metadata
    run_meta = {
        "timestamp": timestamp,
        "code_hash": get_code_hash(),
        "gpu_name": gpu_name,
        "gpu_mem": gpu_mem,
        "config": config,
        "test_cases": [c["id"] for c in TEST_CASES],
    }

    # Save config snapshot
    eval_dir = ROOT / "outputs" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(eval_dir)

    # Run each case
    all_results = []
    for i, case in enumerate(TEST_CASES):
        seed = SEEDS[i % len(SEEDS)]
        print(f"\n\n{'#'*70}")
        print(f"  CASE {i+1}/{len(TEST_CASES)}: {case['id']}")
        print(f"  Prompt: {case['prompt']}")
        print(f"  Seed: {seed}")
        print(f"{'#'*70}")

        result = run_single_case(case, config, seed)
        all_results.append(result)

        # Save intermediate results after each case
        manifest_path = eval_dir / "run_manifest.json"
        run_meta["results"] = all_results
        run_meta["total_runtime"] = f"{(time.time() - start_time) / 60:.1f} min"
        manifest_path.write_text(json.dumps(run_meta, indent=2, default=str), encoding="utf-8")
        print(f"\n  [Saved] Intermediate manifest: {manifest_path}")

        # Print running tally
        completed = sum(1 for r in all_results if r["status"] == "completed")
        failed = sum(1 for r in all_results if r["status"] == "failed")
        print(f"\n  Progress: {completed} completed, {failed} failed, {len(TEST_CASES) - i - 1} remaining")

    # Final report
    run_meta["total_runtime"] = f"{(time.time() - start_time) / 60:.1f} min"
    generate_report(all_results, run_meta)

    # Save final manifest
    manifest_path = eval_dir / "run_manifest.json"
    run_meta["results"] = all_results
    manifest_path.write_text(json.dumps(run_meta, indent=2, default=str), encoding="utf-8")

    # Generate per-case eval JSON and MD
    for r in all_results:
        if r["status"] == "completed":
            case_eval_path = eval_dir / f"manual_eval_{r['case_id']}.json"
            case_eval_path.write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")

    total_min = (time.time() - start_time) / 60
    print(f"\n\n{'='*70}")
    print(f"  EXPERIMENT COMPLETE")
    print(f"  Total time: {total_min:.1f} min")
    print(f"  Results: {eval_dir / 'run_manifest.json'}")
    print(f"  Report: {ROOT / 'reports' / 'phase1_m15_report.md'}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
