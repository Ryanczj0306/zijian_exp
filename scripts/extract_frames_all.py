"""Extract frames from all videos + show keyframe images for comparison."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(os.path.dirname(__file__)).parent

# 1. Extract frames from videos
videos_dir = ROOT / "outputs" / "videos"
debug_dir = ROOT / "outputs" / "debug_lora"
extract_dir = ROOT / "outputs" / "frame_check"
extract_dir.mkdir(parents=True, exist_ok=True)

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("WARNING: cv2 not available, skipping video frame extraction")

if HAS_CV2:
    for vdir in [videos_dir, debug_dir]:
        if not vdir.exists():
            continue
        for mp4 in sorted(vdir.glob("*.mp4")):
            cap = cv2.VideoCapture(str(mp4))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Extract frames 0, 1/4, 1/2, 3/4, last
            indices = [0, total//4, total//2, 3*total//4, total-1]
            print(f"\n--- {mp4.parent.name}/{mp4.name} ({total} frames) ---")
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    arr = np.array(frame)
                    mean = arr.mean()
                    std = arr.std()
                    # Check if frame is essentially blank
                    is_blank = std < 20
                    status = "BLANK!" if is_blank else "OK"
                    print(f"  Frame {idx:4d}: mean={mean:.1f} std={std:.1f} [{status}]")
                    # Save frame
                    out_name = f"{mp4.stem}_f{idx:04d}.png"
                    cv2.imwrite(str(extract_dir / out_name), frame)
            cap.release()

# 2. Check keyframe images
print("\n\n=== KEYFRAME IMAGES ===")
vt_dir = ROOT / "outputs" / "visual_thoughts" / "vchain_test"
if vt_dir.exists():
    for png in sorted(vt_dir.glob("*.png")):
        img = Image.open(png)
        arr = np.array(img)
        print(f"  {png.name}: size={img.size}, mean={arr.mean():.1f}, std={arr.std():.1f}")

print(f"\nExtracted frames saved to: {extract_dir}")
