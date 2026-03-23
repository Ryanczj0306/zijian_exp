# Run this inside a REPL that already has: tokenizer, text_encoder, torch loaded
# Usage: exec(open(r'C:\Users\topazlabs\Desktop\zijian_exp\scripts\_encode_helper.py').read())

import json
from pathlib import Path

ROOT = Path(r'C:\Users\topazlabs\Desktop\zijian_exp')
case_id = "rock_feather"

try:
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
except ImportError:
    prompt_clean = lambda x: x

# Load chain
chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
chain_data = json.loads(chain_path.read_text())
concat_prompt = chain_data["concat_prompt"]
visual_thoughts = chain_data["visual_thoughts"]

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

out_dir = ROOT / "outputs" / "text_embeds" / case_id
out_dir.mkdir(parents=True, exist_ok=True)

# Encode concat prompt
print(f"Encoding concat_prompt: {concat_prompt[:80]}...")
prompt_embeds = encode_single(concat_prompt)
torch.save(prompt_embeds, out_dir / "prompt_embeds.pt")
print(f"  Saved prompt_embeds: {prompt_embeds.shape}")

# Encode negative prompt
neg_embeds = encode_single("")
torch.save(neg_embeds, out_dir / "negative_prompt_embeds.pt")
print(f"  Saved negative_prompt_embeds: {neg_embeds.shape}")

# Encode keyframe captions
kf_embeds = []
for vt in visual_thoughts:
    caption = vt.get("concise_caption", "") if (vt["index"] == 0 and vt.get("concise_caption")) else vt["caption"]
    emb = encode_single(caption)
    kf_embeds.append(emb)
    print(f"  Keyframe {vt['index']}: {caption[:60]}...")
torch.save(kf_embeds, out_dir / "keyframe_embeds.pt")

print(f"\nALL DONE! {len(kf_embeds)} keyframe + 1 prompt + 1 negative embeddings saved to {out_dir}")

# Save metadata
import time
meta = {"case_id": case_id, "concat_prompt": concat_prompt, "num_keyframes": len(visual_thoughts), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
(out_dir / "encode_meta.json").write_text(json.dumps(meta, indent=2))
