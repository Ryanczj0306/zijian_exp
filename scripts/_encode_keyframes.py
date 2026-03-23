"""Encode keyframe captions using memory-efficient text encoder loading.
Uses device_map='auto' to spread across available memory more efficiently."""
import sys, os, gc, json, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
case_id = "rock_feather"
out_dir = ROOT / "outputs" / "text_embeds" / case_id
out_dir.mkdir(parents=True, exist_ok=True)

# Check if already done
if (out_dir / "keyframe_embeds.pt").exists():
    print("keyframe_embeds.pt already exists, exiting")
    sys.exit(0)

# Load chain
chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
chain_data = json.loads(chain_path.read_text())

try:
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
except ImportError:
    prompt_clean = lambda x: x

model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
hf_token = os.getenv("HF_TOKEN")

# Monitor RAM
import psutil
ram = psutil.virtual_memory()
print(f"RAM before load: {ram.available/1024**3:.1f}GB available / {ram.total/1024**3:.1f}GB total")

print("Loading tokenizer...")
from transformers import AutoTokenizer, UMT5EncoderModel
tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", token=hf_token)

# Try loading with 8-bit quantization to halve memory
print("Loading text encoder with max_memory constraint...")
try:
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder",
        torch_dtype=torch.float16, token=hf_token,
        low_cpu_mem_usage=True,
        device_map="cpu",  # Explicit CPU placement with lazy loading
    )
except Exception as e:
    print(f"device_map=cpu failed: {e}, trying without device_map...")
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder",
        torch_dtype=torch.float16, token=hf_token,
        low_cpu_mem_usage=True,
    )

text_encoder.eval()

ram = psutil.virtual_memory()
print(f"RAM after load: {ram.available/1024**3:.1f}GB available")
print("Text encoder loaded!")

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

# Encode prompt + negative if missing
if not (out_dir / "prompt_embeds.pt").exists():
    print("Encoding concat_prompt...")
    torch.save(encode_single(chain_data["concat_prompt"]), out_dir / "prompt_embeds.pt")
    print("  Saved prompt_embeds.pt")

if not (out_dir / "negative_prompt_embeds.pt").exists():
    print("Encoding negative prompt...")
    torch.save(encode_single(""), out_dir / "negative_prompt_embeds.pt")
    print("  Saved negative_prompt_embeds.pt")

# Encode keyframe captions — save each incrementally
kf_embeds = []
for i, vt in enumerate(chain_data["visual_thoughts"]):
    caption = vt.get("concise_caption", "") if (vt["index"] == 0 and vt.get("concise_caption")) else vt["caption"]
    emb = encode_single(caption)
    kf_embeds.append(emb)
    print(f"  KF {vt['index']}: {caption[:60]}...")
    # Save incrementally in case of crash
    torch.save(kf_embeds, out_dir / "keyframe_embeds.pt")

print(f"\nSaved {len(kf_embeds)} keyframe embeddings")

meta = {"case_id": case_id, "concat_prompt": chain_data["concat_prompt"],
        "num_keyframes": len(chain_data["visual_thoughts"]),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
(out_dir / "encode_meta.json").write_text(json.dumps(meta, indent=2))
print("ALL DONE!")

del text_encoder, tokenizer
gc.collect()
