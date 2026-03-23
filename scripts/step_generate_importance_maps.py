"""Phase 2 M2.1: Generate spatial importance maps for existing cases.

Reads an existing chain.json and generates 8x14 importance grids per keyframe
using Gemini. Does NOT re-run Stage A or modify any Phase 1 outputs.

Usage:
  python scripts/step_generate_importance_maps.py rock_feather
  python scripts/step_generate_importance_maps.py --all       # All cases
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id", nargs="?", default=None)
    parser.add_argument("--all", action="store_true", help="Generate maps for all existing cases")
    args = parser.parse_args()

    if not args.case_id and not args.all:
        parser.error("Provide a case_id or use --all")

    # Determine which cases to process
    vt_dir = ROOT / "outputs" / "visual_thoughts"
    if args.all:
        cases = []
        for d in sorted(vt_dir.iterdir()):
            chain_path = d / f"{d.name}_chain.json"
            if chain_path.exists():
                cases.append(d.name)
    else:
        cases = [args.case_id]

    print(f"[M2.1] Generating importance maps for {len(cases)} case(s): {cases}\n")

    from src.schemas import ChainOfThoughts, VisualThought
    from src.llm_planner import generate_importance_maps, load_config

    config = load_config()

    for case_id in cases:
        # Find chain.json
        chain_path = vt_dir / case_id / f"{case_id}_chain.json"
        if not chain_path.exists():
            # Fallback for rock_feather which uses vchain_test
            chain_path = vt_dir / "vchain_test" / "vchain_test_chain.json"
        if not chain_path.exists():
            print(f"  SKIP {case_id}: no chain.json found")
            continue

        chain_data = json.loads(chain_path.read_text())
        chain = ChainOfThoughts(
            user_prompt=chain_data["user_prompt"],
            consequences=chain_data["consequences"],
            visual_thoughts=[VisualThought(**vt) for vt in chain_data["visual_thoughts"]],
            concat_prompt=chain_data["concat_prompt"],
        )

        print(f"{'='*60}")
        print(f"Case: {case_id} ({len(chain.visual_thoughts)} keyframes)")
        print(f"Prompt: {chain.user_prompt}")
        print(f"{'='*60}")

        maps = generate_importance_maps(chain, config=config, name=case_id)

        # Print summary grid visualization (ASCII only for Windows console compat)
        for i, m in enumerate(maps):
            print(f"\n  Keyframe {i} - {m.dynamic_pct}% dynamic")
            print(f"  Reasoning: {m.reasoning[:100]}...")
            for row in m.grid:
                print(f"    {''.join('#' if c else '.' for c in row)}")
            if m.entities:
                for ename, er in m.entities.items():
                    print(f"    {ename}: rows={er.rows}, cols={er.cols}, {er.status}")

        print(f"\n  -> Saved to outputs/visual_thoughts/{case_id}/importance_maps.json\n")

    print("[M2.1] DONE!")


if __name__ == "__main__":
    main()
