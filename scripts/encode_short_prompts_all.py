"""Encode short_prompt_embeds.pt for all existing cases (single text encoder load).

Usage:
  python scripts/encode_short_prompts_all.py
"""
import sys, os, gc, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
import torch
import yaml

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent

def main():
    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    model_id = config["video"]["base_model"]
    hf_token = os.getenv("HF_TOKEN")

    # Find all cases with text_embeds but no short_prompt_embeds
    embed_root = ROOT / "outputs" / "text_embeds"
    cases = []
    for d in sorted(embed_root.iterdir()):
        if d.is_dir() and (d / "prompt_embeds.pt").exists():
            if (d / "short_prompt_embeds.pt").exists():
                print(f"  SKIP {d.name}: short_prompt_embeds.pt already exists")
            else:
                cases.append(d.name)

    if not cases:
        print("All cases already have short_prompt_embeds.pt!")
        return

    print(f"Cases needing short_prompt_embeds: {cases}")

    # Load text encoder once
    from transformers import AutoTokenizer, UMT5EncoderModel
    try:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    except ImportError:
        prompt_clean = lambda x: x

    print("[Encode] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", token=hf_token)
    print("[Encode] Loading text encoder (UMT5EncoderModel)...")
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder", token=hf_token,
        torch_dtype=torch.float16, low_cpu_mem_usage=True)
    text_encoder = text_encoder.eval()
    print(f"[Encode] Text encoder loaded ({sum(p.numel() for p in text_encoder.parameters())/1e9:.1f}B params)")

    max_length = 226

    def encode_single(text):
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

    # Encode for each case
    for case_id in cases:
        embed_dir = embed_root / case_id

        # Find the chain.json to get user_prompt
        chain_path = ROOT / "outputs" / "visual_thoughts" / case_id / f"{case_id}_chain.json"
        if not chain_path.exists():
            chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
        if not chain_path.exists():
            print(f"  WARN: No chain.json for {case_id}, skipping")
            continue

        chain_data = json.loads(chain_path.read_text())
        user_prompt = chain_data.get("user_prompt", "")
        if not user_prompt:
            print(f"  WARN: Empty user_prompt for {case_id}, skipping")
            continue

        print(f"\n[{case_id}] Encoding: '{user_prompt[:80]}'")
        short_embeds = encode_single(user_prompt)
        torch.save(short_embeds, embed_dir / "short_prompt_embeds.pt")
        print(f"[{case_id}] Saved short_prompt_embeds.pt: {short_embeds.shape}")

    # Free text encoder
    del text_encoder, tokenizer
    gc.collect()
    print("\n[DONE] All short_prompt_embeds encoded!")

if __name__ == "__main__":
    main()
