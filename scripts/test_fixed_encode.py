"""Test the fixed _encode_prompt with two-phase loading."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import gc
import numpy as np
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.wan_generator import _encode_prompt, _build_pipeline_no_text_encoder, load_config
from diffusers.utils import export_to_video

config = load_config()
video_cfg = config["video"]
model_id = video_cfg["base_model"]
dtype = getattr(torch, video_cfg["torch_dtype"])
hf_token = os.getenv("HF_TOKEN")

# Test 1: Simple prompt with two-phase loading
prompt = "A rock and a feather falling from the sky"
print(f"=== Test: '{prompt}' ===")

# Phase 1: encode prompt (FIXED version)
print("\n=== Encoding prompt ===")
prompt_embeds, negative_prompt_embeds = _encode_prompt(
    prompt, model_id, dtype, video_cfg["guidance_scale"], hf_token,
)
print(f"  prompt_embeds: shape={prompt_embeds.shape}, dtype={prompt_embeds.dtype}")
print(f"  Non-zero ratio: {(prompt_embeds.abs() > 1e-6).float().mean():.3f}")

# Phase 2: build pipeline
print("\n=== Building pipeline ===")
pipe = _build_pipeline_no_text_encoder(config)

# Generate 5 frames (fast test)
print("\n=== Generating 5 frames ===")
output = pipe(
    prompt_embeds=prompt_embeds,
    negative_prompt_embeds=negative_prompt_embeds,
    height=video_cfg["height"],
    width=video_cfg["width"],
    num_frames=5,
    num_inference_steps=30,
    guidance_scale=video_cfg["guidance_scale"],
    generator=torch.Generator("cpu").manual_seed(42),
)

frames = output.frames[0]
for i, f in enumerate(frames):
    arr = np.array(f)
    print(f"  Frame {i}: mean={arr.mean():.1f} std={arr.std():.1f}")

out_path = "outputs/debug_lora/fixed_rock_feather_5f.mp4"
export_to_video(frames, out_path, fps=16)
print(f"\nSaved: {out_path}")

# Also save frame 0 as PNG for visual check
import cv2
cap = cv2.VideoCapture(out_path)
ret, frame = cap.read()
if ret:
    cv2.imwrite("outputs/debug_lora/fixed_rock_feather_f0.png", frame)
    print("Saved: fixed_rock_feather_f0.png")
cap.release()

del pipe
gc.collect()
torch.cuda.empty_cache()
