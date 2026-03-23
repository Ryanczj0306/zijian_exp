"""Run full generation for all 5 cases with all 4 conditions (Baseline A/B/C + VChain).

Usage:
  python scripts/run_batch_full.py                # All 5 cases, full settings
  python scripts/run_batch_full.py --cases rock_feather ice_melting  # Specific cases
  python scripts/run_batch_full.py --smoke         # Quick test mode

This script:
1. Encodes short_prompt_embeds.pt for any case missing it
2. Deletes old smoke videos
3. Runs each case: LoRA training + 4 condition video generation
4. Reports progress and quality after each video
"""
import sys, os, gc, json, time, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathlib import Path
import argparse

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent

ALL_CASES = ["rock_feather", "ice_melting", "ball_bounce", "candle_wind", "domino_chain"]

def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def delete_old_videos():
    """Delete all previously generated smoke test videos."""
    video_dir = ROOT / "outputs" / "videos"
    if not video_dir.exists():
        return
    count = 0
    for f in video_dir.glob("*.mp4"):
        log(f"  Deleting old video: {f.name}")
        f.unlink()
        count += 1
    log(f"  Deleted {count} old videos")

def validate_video(path):
    """Quick validation of generated video."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        sz = os.path.getsize(str(path))
        return {
            "frames": n, "width": w, "height": h,
            "fps": round(fps, 1), "size_kb": round(sz / 1024, 1),
            "valid": n > 0 and w > 0 and h > 0,
        }
    except Exception as e:
        return {"valid": False, "error": str(e)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=ALL_CASES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baselines", default="a,b,c",
                        help="Baselines to run alongside vchain. Default: 'a,b,c'")
    parser.add_argument("--init-strength", type=float, default=0.6)
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip LoRA training (use existing checkpoints)")
    parser.add_argument("--keep-old-videos", action="store_true")
    args = parser.parse_args()

    log(f"{'='*70}")
    log(f"BATCH RUN: {len(args.cases)} cases × 4 conditions ({'SMOKE' if args.smoke else 'FULL'})")
    log(f"Cases: {args.cases}")
    log(f"Baselines: {args.baselines}")
    log(f"{'='*70}")

    # Step 0: Delete old videos
    if not args.keep_old_videos:
        log("\n[CLEANUP] Deleting old videos...")
        delete_old_videos()

    # Step 1: Encode short prompts (single text encoder load)
    missing_short = []
    for case_id in args.cases:
        embed_dir = ROOT / "outputs" / "text_embeds" / case_id
        if not (embed_dir / "short_prompt_embeds.pt").exists():
            missing_short.append(case_id)

    if missing_short and "a" in args.baselines:
        log(f"\n[ENCODE] Encoding short_prompt_embeds for: {missing_short}")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "encode_short_prompts_all.py")],
            capture_output=False,
        )
        if proc.returncode != 0:
            log("[ERROR] encode_short_prompts_all.py failed!")
            return

    # Step 2: Run each case
    results = {}
    total_start = time.time()

    for i, case_id in enumerate(args.cases):
        log(f"\n{'='*70}")
        log(f"CASE {i+1}/{len(args.cases)}: {case_id}")
        log(f"{'='*70}")

        case_start = time.time()
        cmd = [
            sys.executable, str(ROOT / "scripts" / "run_case.py"),
            case_id,
            "--seed", str(args.seed),
            "--baselines", args.baselines,
            "--init-strength", str(args.init_strength),
        ]
        if args.smoke:
            cmd.append("--smoke")
        if args.skip_train:
            cmd.append("--skip-train")

        proc = subprocess.run(cmd, capture_output=False)
        case_elapsed = round(time.time() - case_start)

        # Report results
        video_dir = ROOT / "outputs" / "videos"
        case_results = {"elapsed": case_elapsed, "videos": {}}

        for mode in ["vchain"] + [f"baseline_{x}" for x in args.baselines.split(",")]:
            vpath = video_dir / f"{case_id}_{mode}.mp4"
            if vpath.exists():
                info = validate_video(vpath)
                case_results["videos"][mode] = info
                status = "OK" if info["valid"] else "FAIL"
                log(f"  {mode}: {status} — {info.get('frames',0)} frames, "
                    f"{info.get('width',0)}x{info.get('height',0)}, "
                    f"{info.get('size_kb',0)}KB")
            else:
                case_results["videos"][mode] = {"valid": False, "error": "not found"}
                log(f"  {mode}: NOT FOUND")

        results[case_id] = case_results
        log(f"\n  Case {case_id} total: {case_elapsed}s ({case_elapsed//60}m {case_elapsed%60}s)")

        # Estimate remaining
        elapsed_total = time.time() - total_start
        remaining_cases = len(args.cases) - (i + 1)
        if remaining_cases > 0:
            avg_per_case = elapsed_total / (i + 1)
            eta = avg_per_case * remaining_cases
            log(f"  ETA for remaining {remaining_cases} cases: ~{eta/60:.0f} min")

    # Final summary
    total_elapsed = round(time.time() - total_start)
    log(f"\n{'='*70}")
    log(f"BATCH COMPLETE: {len(args.cases)} cases in {total_elapsed}s ({total_elapsed//60}m)")
    log(f"{'='*70}")

    log("\nSummary:")
    for case_id, cr in results.items():
        ok = sum(1 for v in cr["videos"].values() if v.get("valid"))
        total = len(cr["videos"])
        log(f"  {case_id}: {ok}/{total} videos OK, {cr['elapsed']}s")

    # Save manifest
    manifest = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "smoke" if args.smoke else "full",
        "baselines": args.baselines,
        "seed": args.seed,
        "total_elapsed": total_elapsed,
        "cases": results,
    }
    manifest_path = ROOT / "outputs" / "eval" / "batch_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log(f"\nManifest saved: {manifest_path}")

if __name__ == "__main__":
    main()
