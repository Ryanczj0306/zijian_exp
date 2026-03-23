"""CLI: Run the LLM CoT planner (Stage 1)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_planner import plan, save_storyboard


def main():
    parser = argparse.ArgumentParser(description="Generate a storyboard from a text prompt using Gemini CoT.")
    parser.add_argument("prompt", type=str, help="Video scene description")
    parser.add_argument("--name", type=str, default="storyboard", help="Output filename (without .json)")
    args = parser.parse_args()

    print(f"Planning storyboard for: {args.prompt!r}")
    storyboard = plan(args.prompt)

    print(f"\n--- Storyboard ---")
    print(f"Background: {storyboard.background}")
    print(f"Entities: {storyboard.entities}")
    print(f"Keyframes: {len(storyboard.keyframes)}")
    for kf in storyboard.keyframes:
        print(f"  [{kf.frame_index:3d}] t={kf.timestamp:.1f}s: {kf.description}")
        for bb in kf.bounding_boxes:
            print(f"        {bb.entity_id}: ({bb.x:.2f}, {bb.y:.2f}, {bb.width:.2f}, {bb.height:.2f})")
    print(f"\nEnhanced prompt: {storyboard.enhanced_prompt[:200]}...")

    out = save_storyboard(storyboard, name=args.name)
    print(f"\nSaved to: {out}")


if __name__ == "__main__":
    main()
