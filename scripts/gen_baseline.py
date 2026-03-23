"""Generate baseline (no LoRA) video for comparison.

Runs in a fresh process to avoid memory fragmentation.
Uses 81 frames like the VChain output for fair comparison.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import gc
import json
import torch
from pathlib import Path

ROOT = Path(os.path.dirname(__file__)).parent

# Load chain for the concat_prompt
from src.schemas import ChainOfThoughts, VisualThought
chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
chain_data = json.loads(chain_path.read_text())
chain = ChainOfThoughts(
    user_prompt=chain_data["user_prompt"],
    consequences=chain_data["consequences"],
    visual_thoughts=[VisualThought(**vt) for vt in chain_data["visual_thoughts"]],
    concat_prompt=chain_data["concat_prompt"],
)

print(f"Prompt: {chain.concat_prompt[:120]}...")

# Use the same pipeline functions
from src.wan_generator import _encode_prompt, load_config
from src.wan_generator import _build_pipeline_no_text_encoder
from diffusers.utils import export_to_video

config = load_config()
video_cfg = config["video"]
model_id = video_cfg["base_model"]
dtype = getattr(torch, video_cfg["torch_dtype"])
hf_token = os.getenv("HF_TOKEN")

# Phase 1: encode prompt
print("\n[Phase 1] Encoding prompt...")
prompt_embeds, negative_prompt_embeds = _encode_prompt(
    chain.concat_prompt, model_id, dtype,
    video_cfg["guidance_scale"], hf_token,
)

# Force garbage collection after text encoder
gc.collect()
torch.cuda.empty_cache()

# Phase 2: build pipeline
print("\n[Phase 2] Building pipeline...")
pipe = _build_pipeline_no_text_encoder(config)

# Generate
num_frames = 81
generator = torch.Generator(device="cpu").manual_seed(42)

print(f"\n[Phase 3] Generating {num_frames} frames, 50 steps...")
print(f"  GPU: {video_cfg.get('device', 'cuda:0')}")
output = pipe(
    prompt_embeds=prompt_embeds,
    negative_prompt_embeds=negative_prompt_embeds,
    height=video_cfg["height"],
    width=video_cfg["width"],
    num_frames=num_frames,
    num_inference_steps=video_cfg["num_inference_steps"],
    guidance_scale=video_cfg["guidance_scale"],
    generator=generator,
)

out_path = ROOT / "outputs" / "videos" / "baseline_output.mp4"
export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])
print(f"\n[DONE] Baseline saved: {out_path}")
print(f"  Size: {out_path.stat().st_size / 1024:.1f} KB")
