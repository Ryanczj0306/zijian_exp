"""Pre-encode all text embeddings and save to disk.

This is the most memory-hungry step (UMT5-XXL = 9.4GB fp16).
Run this FIRST in a clean process, then all subsequent steps
just load the small embedding tensors from disk.

Usage:
  python step_encode_texts.py <case_id>
  python step_encode_texts.py <case_id> --encode-short   # Also encode short user prompt (for Baseline A)
"""
import sys, os, gc, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from pathlib import Path
import torch
import yaml

ROOT = Path(os.path.dirname(__file__)).parent

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id", nargs="?", default="rock_feather")
    parser.add_argument("--encode-short", action="store_true",
                        help="Also encode the short user prompt (for Baseline A)")
    args = parser.parse_args()
    case_id = args.case_id

    # Load chain
    from src.schemas import ChainOfThoughts, VisualThought
    chain_path = ROOT / "outputs" / "visual_thoughts" / case_id / f"{case_id}_chain.json"
    if not chain_path.exists():
        chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"

    print(f"[Encode] Loading chain from {chain_path}")
    chain_data = json.loads(chain_path.read_text())
    chain = ChainOfThoughts(
        user_prompt=chain_data["user_prompt"],
        consequences=chain_data["consequences"],
        visual_thoughts=[VisualThought(**vt) for vt in chain_data["visual_thoughts"]],
        concat_prompt=chain_data["concat_prompt"],
    )

    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    model_id = config["video"]["base_model"]
    hf_token = os.getenv("HF_TOKEN")
    guidance_scale = config["video"]["guidance_scale"]

    # Import prompt_clean
    try:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    except ImportError:
        prompt_clean = lambda x: x

    # Load tokenizer + text encoder
    from transformers import AutoTokenizer, UMT5EncoderModel

    print("[Encode] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", token=hf_token)

    print("[Encode] Loading text encoder (9.4GB fp16, this is the heavy part)...")
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder",
        torch_dtype=torch.float16, token=hf_token,
        low_cpu_mem_usage=True,
    )
    text_encoder.eval()
    print("[Encode] Text encoder loaded!")

    max_length = 226

    def encode_single(text: str) -> torch.Tensor:
        text = prompt_clean(text)
        inputs = tokenizer(
            [text], max_length=max_length,
            padding="max_length", truncation=True,
            add_special_tokens=True, return_attention_mask=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            embeds = text_encoder(inputs.input_ids, inputs.attention_mask).last_hidden_state
        embeds = embeds.to(dtype=torch.float16)
        seq_len = inputs.attention_mask.gt(0).sum(dim=1).long()
        embeds = [u[:v] for u, v in zip(embeds, seq_len)]
        embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_length - u.size(0), u.size(1))]) for u in embeds],
            dim=0,
        )
        return embeds

    out_dir = ROOT / "outputs" / "text_embeds" / case_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Encode concat_prompt (for video generation)
    print(f"[Encode] Encoding concat_prompt: {chain.concat_prompt[:80]}...")
    prompt_embeds = encode_single(chain.concat_prompt)
    torch.save(prompt_embeds, out_dir / "prompt_embeds.pt")

    # 2. Encode negative prompt (empty string for CFG)
    if guidance_scale > 1.0:
        neg_embeds = encode_single("")
        torch.save(neg_embeds, out_dir / "negative_prompt_embeds.pt")

    # 3. Encode per-keyframe captions (for LoRA training)
    kf_embeds = []
    for vt in chain.visual_thoughts:
        caption = vt.concise_caption if (vt.index == 0 and vt.concise_caption) else vt.caption
        emb = encode_single(caption)
        kf_embeds.append(emb)
        print(f"  Keyframe {vt.index}: {caption[:60]}...")
    torch.save(kf_embeds, out_dir / "keyframe_embeds.pt")

    # 4. Encode short user prompt (for Baseline A — vanilla T2V with minimal prompt)
    short_embeds = None
    if args.encode_short:
        user_prompt = chain_data.get("user_prompt", chain.user_prompt)
        print(f"[Encode] Encoding short user prompt: '{user_prompt[:80]}...'")
        short_embeds = encode_single(user_prompt)
        torch.save(short_embeds, out_dir / "short_prompt_embeds.pt")

    # Free text encoder
    del text_encoder, tokenizer
    gc.collect()

    print(f"\n[Encode] DONE! Saved to {out_dir}")
    print(f"  prompt_embeds.pt: {prompt_embeds.shape}")
    print(f"  negative_prompt_embeds.pt: {neg_embeds.shape if guidance_scale > 1.0 else 'N/A'}")
    print(f"  keyframe_embeds.pt: {len(kf_embeds)} embeddings")
    if short_embeds is not None:
        print(f"  short_prompt_embeds.pt: {short_embeds.shape}")

    # Save metadata
    meta = {
        "case_id": case_id,
        "concat_prompt": chain.concat_prompt,
        "user_prompt": chain_data.get("user_prompt", chain.user_prompt),
        "num_keyframes": len(chain.visual_thoughts),
        "guidance_scale": guidance_scale,
        "model_id": model_id,
        "has_short_prompt": short_embeds is not None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "encode_meta.json").write_text(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
