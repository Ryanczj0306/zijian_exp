"""CLI: Run VChain Visual Thought Reasoning (Stage A)."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_planner import reason_visual_thoughts


def main():
    parser = argparse.ArgumentParser(description="Generate Chain of Visual Thoughts from a text prompt.")
    parser.add_argument("prompt", type=str, help="Video scene description")
    parser.add_argument("--name", type=str, default="vchain", help="Output name prefix")
    args = parser.parse_args()

    print(f"=== VChain Visual Thought Reasoning ===")
    print(f"Prompt: {args.prompt!r}\n")

    t0 = time.time()
    chain = reason_visual_thoughts(args.prompt, name=args.name)
    elapsed = time.time() - t0

    print(f"\n=== Results ({elapsed:.1f}s) ===")
    print(f"Keyframes: {len(chain.visual_thoughts)}")
    print(f"Consequences: {chain.consequences}")
    print(f"\nConcat prompt:\n  {chain.concat_prompt}")
    print(f"\nKeyframe images:")
    for vt in chain.visual_thoughts:
        tag = " [TERMINAL]" if vt.is_terminal else ""
        print(f"  [{vt.index}] {Path(vt.image_path).name}{tag}")
        print(f"      {vt.caption[:100]}")


if __name__ == "__main__":
    main()
