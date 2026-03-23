"""CLI: Run the full VChain pipeline (Stage A → B → C) with timeline tracking."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_vchain_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run full VChain pipeline: reasoning → LoRA tune → video.")
    parser.add_argument("prompt", type=str, help="Video scene description")
    parser.add_argument("--name", type=str, default="vchain", help="Output name prefix")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"\n{'=' * 70}")
    print(f"  VChain Pipeline: CoT-Guided Video Generation")
    print(f"  [ ] Stage A: CoT Reasoning -> [ ] Stage B: LoRA Tuning -> [ ] Stage C: Video Gen")
    print(f"{'=' * 70}")
    print(f"  Prompt : {args.prompt!r}")
    print(f"  Name   : {args.name}")
    print(f"  Seed   : {args.seed}")
    print(f"{'=' * 70}\n")

    t0 = time.time()
    video_path = run_vchain_pipeline(args.prompt, name=args.name, seed=args.seed)
    elapsed = time.time() - t0

    m, s = divmod(int(elapsed), 60)
    print(f"\n{'=' * 70}")
    print(f"  [OK] Pipeline complete in {m}m{s:02d}s")
    print(f"  Output: {video_path}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
