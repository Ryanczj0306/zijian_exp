"""CLI: Run the full CoT → Conditions → Video pipeline."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run full CoT-guided video generation pipeline.")
    parser.add_argument("prompt", type=str, help="Video scene description")
    parser.add_argument("--name", type=str, default="pipeline", help="Output name prefix")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"=== CoT-Guided Video Generation ===")
    print(f"Prompt: {args.prompt!r}\n")

    t0 = time.time()
    video_path = run_pipeline(args.prompt, name=args.name, seed=args.seed)
    elapsed = time.time() - t0

    print(f"\n=== Pipeline complete in {elapsed:.1f}s ===")
    print(f"Output: {video_path}")


if __name__ == "__main__":
    main()
