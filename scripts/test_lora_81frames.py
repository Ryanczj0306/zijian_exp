"""Test LoRA at scale=0.3 with full 81 frames to verify the fix."""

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

    prompt = "A rock and a feather are suspended in a clear blue sky.. Then A large grey rock is falling, positioned in the upper left of the clear blue sky. A white feather is falling and drifting slightly to the right, positioned in the upper right of the clear blue sky.. Then A large grey rock is falling rapidly, positioned in the lower left of a clear blue sky. A white feather is falling slowly and drifting further to the right, positioned in the upper right of the clear blue sky.. Then A large grey rock is impacting the ground, creating a small cloud of dust. The rock is positioned on the ground at the bottom left of the frame. A white feather is falling slowly, positioned in the mid-right of the clear blue sky above the horizon.. Then A white feather is resting softly on the dry ground, positioned in the middle of the frame. The large grey rock is resting on the ground in the lower left of the frame, partially obscured by a small cloud of settled dust.."
    num_frames = 81  # Full length
    seed = 42

    # Phase 1
    print("=== Encoding prompt ===")
    prompt_embeds, neg_embeds = _encode_prompt(
        prompt, model_id, dtype, video_cfg["guidance_scale"],
    )

    # Phase 2
    print("\n=== Building pipeline ===")
    pipe = _build_pipeline_no_text_encoder(config)
    pipe.load_lora_weights(str(lora_dir))

    # Get actual adapter name
    adapters = pipe.get_list_adapters()
    adapter_name = list(adapters.get("transformer", []))[0]
    print(f"Adapter name: {adapter_name}")

    for scale in [0.3, 0.5]:
        print(f"\n{'='*60}")
        print(f"  81 frames, LoRA scale = {scale}")
        print(f"{'='*60}")

        pipe.set_adapters([adapter_name], adapter_weights=[scale])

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

        name = f"81f_lora_s{scale:.1f}"
        out_path = out_dir / f"{name}.mp4"
        export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])

        # Analyze frames
        frames = output.frames[0]
        check_indices = [0, 20, 40, 60, 80]
        for fi in check_indices:
            if fi < len(frames):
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
