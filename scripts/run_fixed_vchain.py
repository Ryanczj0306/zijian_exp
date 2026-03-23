"""Re-run VChain Stage B + C with fixed text encoding.

Stage A (keyframes) already done — reuse existing chain data.
Stage B: Re-train LoRA with fixed text embeddings (500 steps).
Stage C: Generate video with fixed prompt encoding.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import time
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

ROOT = Path(os.path.dirname(__file__)).parent

# Load existing chain
from src.schemas import ChainOfThoughts, VisualThought

chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
chain_data = json.loads(chain_path.read_text())
chain = ChainOfThoughts(
    user_prompt=chain_data["user_prompt"],
    consequences=chain_data["consequences"],
    visual_thoughts=[VisualThought(**vt) for vt in chain_data["visual_thoughts"]],
    concat_prompt=chain_data["concat_prompt"],
)

print("=" * 70)
print("  VChain Pipeline (FIXED text encoding)")
print(f"  Prompt: {chain.user_prompt}")
print(f"  Keyframes: {len(chain.visual_thoughts)}")
print(f"  Concat prompt: {chain.concat_prompt[:120]}...")
print("=" * 70)

# ── Stage B: LoRA Training (with fixed text encoding) ──
print("\n[Stage B] Sparse Inference-Time Tuning...")
t0 = time.time()

from src.condition_adapter import sparse_tune
from src.pipeline import load_config

config = load_config()
# Use "all" attention for better coverage
config["vchain"]["lora_target"] = "all"
config["vchain"]["train_steps"] = 500

lora_path = sparse_tune(chain, config=config, name="vchain_fixed")
t_b = time.time() - t0
print(f"\n[Stage B] Done in {t_b:.0f}s, LoRA: {lora_path}")

# ── Stage C: Video Generation ──
print("\n[Stage C] Video Generation with LoRA...")
t0 = time.time()

from src.wan_generator import generate_with_lora

video_path = generate_with_lora(
    chain, lora_path, config=config,
    output_name="vchain_fixed_output",
    seed=42,
    lora_scale=0.3,
)
t_c = time.time() - t0
print(f"\n[Stage C] Done in {t_c:.0f}s, Video: {video_path}")

# ── Also generate WITHOUT LoRA for comparison ──
print("\n[Baseline] Generating without LoRA for comparison...")
t0 = time.time()

from src.wan_generator import generate

baseline_path = generate(
    prompt=chain.concat_prompt,
    config=config,
    num_frames=81,
    seed=42,
)
# Rename baseline
import shutil
final_baseline = ROOT / "outputs" / "videos" / "baseline_fixed_output.mp4"
shutil.move(str(baseline_path), str(final_baseline))
t_base = time.time() - t0
print(f"\n[Baseline] Done in {t_base:.0f}s, Video: {final_baseline}")

print("\n" + "=" * 70)
print("  PIPELINE COMPLETE")
print(f"  Stage B (LoRA): {t_b:.0f}s")
print(f"  Stage C (Video): {t_c:.0f}s")
print(f"  Baseline: {t_base:.0f}s")
print(f"  VChain+LoRA: {video_path}")
print(f"  Baseline:    {final_baseline}")
print("=" * 70)
