"""Extract comparison frames and run automated evaluation for a completed case."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pathlib import Path
import cv2
import numpy as np

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
EXTRACT_FRAMES = [0, 16, 32, 48, 64, 80]

def extract_frames(video_path, out_dir, frame_indices):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for idx in frame_indices:
        if idx >= total:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(str(out_dir / f"frame_{idx:04d}.png"), frame)
    cap.release()
    print(f"  Extracted {min(len(frame_indices), total)} frames to {out_dir}")

def side_by_side(vchain_dir, baseline_dir, out_dir, frame_indices):
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in frame_indices:
        vp = vchain_dir / f"frame_{idx:04d}.png"
        bp = baseline_dir / f"frame_{idx:04d}.png"
        if not vp.exists() or not bp.exists():
            continue
        v = cv2.imread(str(vp))
        b = cv2.imread(str(bp))
        h, w = v.shape[:2]
        canvas = np.zeros((h + 40, w * 2 + 20, 3), dtype=np.uint8)
        cv2.putText(canvas, "VChain+LoRA", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(canvas, "Baseline", (w + 30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 128, 255), 2)
        canvas[40:40+h, 0:w] = v
        canvas[40:40+h, w+20:w*2+20] = b
        cv2.imwrite(str(out_dir / f"compare_{idx:04d}.png"), canvas)
    print(f"  Side-by-side saved to {out_dir}")

def evaluate_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return {"error": "no frames"}
    arr = np.array(frames, dtype=np.float32)
    means = arr.mean(axis=(1, 2, 3))
    blank = int((means < 10).sum())
    if len(arr) > 1:
        diffs = np.abs(arr[1:] - arr[:-1])
        td_mean = float(diffs.mean())
        fd = diffs.mean(axis=(1, 2, 3))
        thresh = fd.mean() + 3 * fd.std()
        jumps = int((fd > thresh).sum())
    else:
        td_mean = 0; jumps = 0
    return {
        "total_frames": len(frames),
        "blank_frames": blank,
        "temporal_diff_mean": round(td_mean, 2),
        "temporal_jumps": jumps,
        "brightness_mean": round(float(means.mean()), 2),
        "brightness_std": round(float(means.std()), 2),
        "file_size_kb": round(os.path.getsize(str(path)) / 1024, 1),
    }

def main():
    case_id = sys.argv[1] if len(sys.argv) > 1 else "rock_feather"

    videos_dir = ROOT / "outputs" / "videos"
    eval_dir = ROOT / "outputs" / "eval" / case_id
    eval_dir.mkdir(parents=True, exist_ok=True)

    vchain_path = videos_dir / f"{case_id}_vchain.mp4"
    baseline_path = videos_dir / f"{case_id}_baseline.mp4"

    if not vchain_path.exists() or not baseline_path.exists():
        print(f"Missing videos for {case_id}")
        return

    # Extract frames
    print(f"[Eval] Extracting frames for {case_id}...")
    vchain_frames = eval_dir / "frames" / "vchain"
    baseline_frames = eval_dir / "frames" / "baseline"
    extract_frames(vchain_path, vchain_frames, EXTRACT_FRAMES)
    extract_frames(baseline_path, baseline_frames, EXTRACT_FRAMES)

    # Side-by-side
    compare_dir = eval_dir / "compare"
    side_by_side(vchain_frames, baseline_frames, compare_dir, EXTRACT_FRAMES)

    # Automated evaluation
    print(f"[Eval] Running automated metrics...")
    v_eval = evaluate_video(vchain_path)
    b_eval = evaluate_video(baseline_path)

    result = {
        "case_id": case_id,
        "vchain_metrics": v_eval,
        "baseline_metrics": b_eval,
        "comparison": {
            "size_ratio": round(v_eval["file_size_kb"] / max(b_eval["file_size_kb"], 0.1), 2),
            "vchain_smoother": v_eval["temporal_diff_mean"] < b_eval["temporal_diff_mean"],
            "vchain_less_blank": v_eval["blank_frames"] <= b_eval["blank_frames"],
        }
    }

    eval_path = eval_dir / f"eval_metrics.json"
    eval_path.write_text(json.dumps(result, indent=2))
    print(f"\n[Eval] Results:")
    print(f"  VChain: {v_eval}")
    print(f"  Baseline: {b_eval}")
    print(f"  Size ratio (VChain/Baseline): {result['comparison']['size_ratio']}x")
    print(f"  Saved: {eval_path}")

if __name__ == "__main__":
    main()
