"""CLI: Render condition frames from a storyboard JSON (Stage 2)."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.condition_adapter import generate_conditions
from src.schemas import Storyboard


def main():
    parser = argparse.ArgumentParser(description="Render condition frames from a storyboard JSON.")
    parser.add_argument("storyboard", type=str, help="Path to storyboard JSON file")
    args = parser.parse_args()

    sb_path = Path(args.storyboard)
    storyboard = Storyboard.model_validate_json(sb_path.read_text(encoding="utf-8"))

    print(f"Storyboard: {storyboard.prompt}")
    print(f"Entities: {storyboard.entities}")
    print(f"Keyframes: {len(storyboard.keyframes)}")

    frames = generate_conditions(storyboard, save=True)
    print(f"Generated {len(frames)} condition frames")
    print(f"Saved to: outputs/conditions/")


if __name__ == "__main__":
    main()
