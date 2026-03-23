"""CLI: Run Wan T2V video generation (Stage 3)."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.wan_generator import generate


def main():
    parser = argparse.ArgumentParser(description="Generate video from text prompt using Wan2.1-T2V.")
    parser.add_argument("prompt", type=str, help="Text prompt for video generation")
    parser.add_argument("--num-frames", type=int, default=None, help="Override number of frames (default from config)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"Prompt: {args.prompt!r}")
    print(f"Frames: {args.num_frames or 'default from config'}")

    t0 = time.time()
    out_path = generate(args.prompt, num_frames=args.num_frames, seed=args.seed)
    elapsed = time.time() - t0

    print(f"Done in {elapsed:.1f}s")
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
