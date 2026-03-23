"""Quick test: LoRA at different scales (0.1, 0.3, 0.5, 1.0).

Base model already confirmed working. This script only tests LoRA influence.
Uses 17 frames for speed (~5 min each).
"""

import gc
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.wan_generator import _encode_prompt, _build_pipeline_no_text_encoder, load_config
from diffusers.utils import export_to_video

ROOT = Path(__file__).resolve().parent.parent


def main():
    config = load_config()
    video_cfg = config["video"]
    model_id = video_cfg["base_model"]
    dtype = getattr(torch, video_cfg["torch_dtype"])

    lora_dir = ROOT / "outputs" / "lora_checkpoints" / "vchain_test"
    out_dir = ROOT / "outputs" / "debug_lora"
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt = "A rock falls from a cliff edge. Then the rock tumbles through the air. Then the rock hits the ground and shatters."
    num_frames = 17
    seed = 42

    # Phase 1: encode prompt (once)
    print("=== Encoding prompt ===")
    prompt_embeds, neg_embeds = _encode_prompt(
        prompt, model_id, dtype, video_cfg["guidance_scale"],
    )

    # Phase 2: build pipeline + load LoRA
    print("\n=== Building pipeline ===")
    pipe = _build_pipeline_no_text_encoder(config)
    pipe.load_lora_weights(str(lora_dir))
    print(f"LoRA loaded from {lora_dir}")

    scales = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]

    for scale in scales:
        print(f"\n{'='*60}")
        print(f"  LoRA scale = {scale}")
        print(f"{'='*60}")

        pipe.set_adapters(["default_0"], adapter_weights=[scale])

        generator = torch.Generator(device="cpu").manual_seed(seed)

        output = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            height=video_cfg["height"],
            width=video_cfg["width"],
            num_frames=num_frames,
            num_inference_steps=video_cfg["num_inference_steps"],
            guidance_scale=video_cfg["guidance_scale"],
            generator=generator,
        )

        name = f"lora_s{scale:.1f}"
        out_path = out_dir / f"{name}.mp4"
        export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])

        # Analyze frames
        frames = output.frames[0]
        for i, fi in enumerate([0, len(frames)//2, len(frames)-1]):
            arr = np.array(frames[fi])
            print(f"  Frame {fi:2d}: mean={arr.mean():.1f} std={arr.std():.1f} range=[{arr.min()},{arr.max()}]")

        print(f"  Saved: {out_path}")

    pipe.unload_lora_weights()
    del pipe
    torch.cuda.empty_cache()
    gc.collect()
    print("\n=== Done! ===")


if __name__ == "__main__":
    main()
