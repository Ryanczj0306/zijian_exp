"""Debug blank video frames from LoRA-loaded generation.

Tests:
1. Base model (no LoRA) with concat_prompt
2. LoRA at scale 0.3
3. LoRA at scale 0.5
4. LoRA at scale 1.0 (current default)

This generates 17-frame clips (fast) to compare LoRA influence.
"""

import gc
import json
import sys
from pathlib import Path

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

    # Load the concat_prompt from visual thoughts
    vt_dir = ROOT / "outputs" / "visual_thoughts"
    chain_files = list(vt_dir.glob("*_chain.json"))
    if chain_files:
        with open(chain_files[0]) as f:
            chain_data = json.load(f)
        concat_prompt = chain_data.get("concat_prompt", "")
        print(f"Concat prompt ({len(concat_prompt)} chars): {concat_prompt[:200]}...")
    else:
        concat_prompt = "A rock falls from a cliff edge. Then the rock tumbles through the air. Then the rock hits the ground and shatters."
        print(f"Using fallback prompt: {concat_prompt}")

    # Also test with a simple short prompt
    simple_prompt = "A large rock falls from a cliff and hits the ground, creating dust clouds, cinematic, 4K"

    num_frames = 17  # Fast test
    seed = 42

    # ── Phase 1: Encode prompts ──
    print("\n=== Encoding concat_prompt ===")
    concat_embeds, concat_neg = _encode_prompt(
        concat_prompt, model_id, dtype, video_cfg["guidance_scale"],
    )
    print(f"  prompt_embeds: {concat_embeds.shape}, device={concat_embeds.device}")

    print("\n=== Encoding simple_prompt ===")
    simple_embeds, simple_neg = _encode_prompt(
        simple_prompt, model_id, dtype, video_cfg["guidance_scale"],
    )

    # ── Phase 2: Build pipeline ──
    print("\n=== Building pipeline ===")
    pipe = _build_pipeline_no_text_encoder(config)

    tests = [
        # (name, prompt_embeds, neg_embeds, lora, scale)
        ("01_base_simple", simple_embeds, simple_neg, False, 0),
        ("02_base_concat", concat_embeds, concat_neg, False, 0),
        ("03_lora_scale03", concat_embeds, concat_neg, True, 0.3),
        ("04_lora_scale05", concat_embeds, concat_neg, True, 0.5),
        ("05_lora_scale10", concat_embeds, concat_neg, True, 1.0),
    ]

    lora_loaded = False

    for name, p_emb, n_emb, use_lora, scale in tests:
        print(f"\n{'='*60}")
        print(f"  Test: {name} (lora={use_lora}, scale={scale})")
        print(f"{'='*60}")

        # Load/unload LoRA as needed
        if use_lora and not lora_loaded:
            pipe.load_lora_weights(str(lora_dir))
            lora_loaded = True
            print(f"  LoRA loaded from {lora_dir}")
        elif not use_lora and lora_loaded:
            pipe.unload_lora_weights()
            lora_loaded = False
            print("  LoRA unloaded")

        # Set LoRA scale via set_adapters
        if use_lora:
            pipe.set_adapters(["default"], adapter_weights=[scale])
            print(f"  LoRA scale set to {scale}")

        generator = torch.Generator(device="cpu").manual_seed(seed)

        # Build kwargs
        kwargs = dict(
            prompt_embeds=p_emb,
            negative_prompt_embeds=n_emb,
            height=video_cfg["height"],
            width=video_cfg["width"],
            num_frames=num_frames,
            num_inference_steps=video_cfg["num_inference_steps"],
            guidance_scale=video_cfg["guidance_scale"],
            generator=generator,
        )

        output = pipe(**kwargs)

        out_path = out_dir / f"{name}.mp4"
        export_to_video(output.frames[0], str(out_path), fps=video_cfg["fps"])
        print(f"  Saved: {out_path}")

        # Quick pixel analysis
        import numpy as np
        frames = output.frames[0]  # list of PIL images
        first = np.array(frames[0])
        mid = np.array(frames[len(frames)//2])
        print(f"  Frame 0:   mean={first.mean():.1f} std={first.std():.1f} range=[{first.min()},{first.max()}]")
        print(f"  Frame mid: mean={mid.mean():.1f} std={mid.std():.1f} range=[{mid.min()},{mid.max()}]")

    if lora_loaded:
        pipe.unload_lora_weights()

    del pipe
    torch.cuda.empty_cache()
    gc.collect()
    print("\n=== All debug tests complete! ===")


if __name__ == "__main__":
    main()
