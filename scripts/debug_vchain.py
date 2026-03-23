"""Debug VChain pipeline: verify VAE latents, text embeddings, and LoRA training."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import torch
import gc
import random
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

ROOT = Path(os.path.dirname(__file__)).parent

import yaml
with open(ROOT / "config.yaml") as f:
    config = yaml.safe_load(f)

video_cfg = config["video"]
vchain_cfg = config["vchain"]
model_id = video_cfg["base_model"]
hf_token = os.getenv("HF_TOKEN")

# Load the chain data
chain_path = ROOT / "outputs" / "visual_thoughts" / "vchain_test" / "vchain_test_chain.json"
chain_data = json.loads(chain_path.read_text())

print("=" * 70)
print("  DEBUG: VChain Pipeline Verification")
print("=" * 70)

# ══════════════════════════════════════════════════════════════════════
# Step 1: Verify keyframe images
# ══════════════════════════════════════════════════════════════════════
print("\n[1] KEYFRAME IMAGES")
for vt in chain_data["visual_thoughts"]:
    img_path = vt["image_path"]
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    print(f"  KF {vt['index']}: size={img.size}, mean={arr.mean():.1f}, std={arr.std():.1f}, caption='{vt['caption'][:80]}...'")

# ══════════════════════════════════════════════════════════════════════
# Step 2: Verify VAE latents (encode → decode roundtrip)
# ══════════════════════════════════════════════════════════════════════
print("\n[2] VAE LATENT VERIFICATION")
from diffusers import AutoencoderKLWan

h, w = video_cfg["height"], video_cfg["width"]
print(f"  Resolution: {w}x{h} (Wan 1.3B native)")

print("  Loading VAE (float32 for encoding)...")
vae = AutoencoderKLWan.from_pretrained(
    model_id, subfolder="vae", torch_dtype=torch.float32,
)
vae = vae.to("cuda:1")
vae.eval()

preprocess = transforms.Compose([
    transforms.Resize((h, w)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

debug_dir = ROOT / "outputs" / "debug_lora"
debug_dir.mkdir(parents=True, exist_ok=True)

for vt in chain_data["visual_thoughts"]:
    img = Image.open(vt["image_path"]).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0).to("cuda:1")  # [1,3,H,W]
    img_tensor = img_tensor.unsqueeze(2)  # [1,3,1,H,W] — video format T=1

    with torch.no_grad():
        latent = vae.encode(img_tensor).latent_dist.sample()

    has_nan = torch.isnan(latent).any().item()
    has_inf = torch.isinf(latent).any().item()
    print(f"  KF {vt['index']}: latent shape={latent.shape}, "
          f"mean={latent.mean():.4f}, std={latent.std():.4f}, "
          f"min={latent.min():.4f}, max={latent.max():.4f}, "
          f"NaN={has_nan}, Inf={has_inf}")

    # Decode back to image to verify roundtrip
    with torch.no_grad():
        decoded = vae.decode(latent).sample  # [1,3,1,H,W]

    # Convert to PIL
    decoded = decoded.squeeze(2).squeeze(0)  # [3,H,W]
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    decoded_np = (decoded.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    decoded_img = Image.fromarray(decoded_np)
    out_path = debug_dir / f"vae_roundtrip_kf{vt['index']}.png"
    decoded_img.save(str(out_path))
    print(f"       Roundtrip saved: {out_path.name}")

del vae
torch.cuda.empty_cache()
gc.collect()

# ══════════════════════════════════════════════════════════════════════
# Step 3: Verify text embeddings (FIXED version)
# ══════════════════════════════════════════════════════════════════════
print("\n[3] TEXT EMBEDDING VERIFICATION (fixed encoding)")
from transformers import AutoTokenizer, UMT5EncoderModel
try:
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
except ImportError:
    prompt_clean = lambda x: x

tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", token=hf_token)
text_encoder = UMT5EncoderModel.from_pretrained(
    model_id, subfolder="text_encoder",
    torch_dtype=torch.float16, token=hf_token,
    low_cpu_mem_usage=True,
)
text_encoder.eval()

max_seq_len = 226
for vt in chain_data["visual_thoughts"]:
    caption = vt.get("concise_caption") or vt["caption"] if vt["index"] == 0 else vt["caption"]
    caption = prompt_clean(caption)
    tokens = tokenizer(
        [caption], max_length=max_seq_len,
        padding="max_length", truncation=True,
        add_special_tokens=True, return_attention_mask=True,
        return_tensors="pt",
    )
    mask = tokens.attention_mask
    with torch.no_grad():
        emb = text_encoder(tokens.input_ids, mask).last_hidden_state

    # Apply seq_lens masking
    seq_len = mask.gt(0).sum(dim=1).long().item()
    emb = emb.to(dtype=torch.float16)

    non_zero = (emb.abs() > 1e-6).float().mean().item()
    print(f"  KF {vt['index']}: tokens={seq_len}, non-zero={non_zero:.3f}, "
          f"emb_mean={emb.mean():.4f}, emb_std={emb.std():.4f}")

del text_encoder, tokenizer
gc.collect()

# ══════════════════════════════════════════════════════════════════════
# Step 4: Quick LoRA training with loss logging
# ══════════════════════════════════════════════════════════════════════
print("\n[4] LoRA TRAINING (50 steps, loss monitoring)")
print("  Re-loading components for training test...")

# Re-do latent caching
from src.condition_adapter import _precache_latents
from src.schemas import ChainOfThoughts, VisualThought

chain = ChainOfThoughts(
    user_prompt=chain_data["user_prompt"],
    consequences=chain_data["consequences"],
    visual_thoughts=[VisualThought(**vt) for vt in chain_data["visual_thoughts"]],
    concat_prompt=chain_data["concat_prompt"],
)

latent_pairs = _precache_latents(chain, config)

# Re-encode captions with FIXED method
from src.wan_generator import _encode_prompt

print("  Loading text encoder for caption encoding...")
tokenizer2 = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", token=hf_token)
text_encoder2 = UMT5EncoderModel.from_pretrained(
    model_id, subfolder="text_encoder",
    torch_dtype=torch.float16, token=hf_token,
    low_cpu_mem_usage=True,
)
text_encoder2.eval()

text_embeds_cache = []
for _, caption in latent_pairs:
    caption = prompt_clean(caption)
    toks = tokenizer2(
        [caption], max_length=226, padding="max_length", truncation=True,
        add_special_tokens=True, return_attention_mask=True, return_tensors="pt",
    )
    with torch.no_grad():
        emb = text_encoder2(toks.input_ids, toks.attention_mask).last_hidden_state
    emb = emb.to(dtype=torch.float16)
    seq_len = toks.attention_mask.gt(0).sum(dim=1).long()
    emb = [u[:v] for u, v in zip(emb, seq_len)]
    emb = torch.stack(
        [torch.cat([u, u.new_zeros(226 - u.size(0), u.size(1))]) for u in emb], dim=0,
    )
    text_embeds_cache.append(emb.cpu())

del text_encoder2, tokenizer2
gc.collect()

# Load transformer + LoRA
from diffusers import WanTransformer3DModel
from peft import LoraConfig, get_peft_model

print("  Loading transformer for LoRA training...")
transformer = WanTransformer3DModel.from_pretrained(
    model_id, subfolder="transformer",
    torch_dtype=torch.float16, low_cpu_mem_usage=True,
)
transformer = transformer.to("cuda:1")
transformer.enable_gradient_checkpointing()

# Target ALL attention + MLP linear layers
lora_cfg = LoraConfig(
    r=vchain_cfg["lora_rank"],
    lora_alpha=vchain_cfg["lora_alpha"],
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.0,
)
transformer = get_peft_model(transformer, lora_cfg)
transformer.print_trainable_parameters()

optimizer = torch.optim.AdamW(transformer.parameters(), lr=vchain_cfg["learning_rate"])
transformer.train()

losses = []
print("\n  Step | Loss")
print("  -----|--------")
for step in range(1, 51):
    idx = random.randint(0, len(latent_pairs) - 1)
    x1 = latent_pairs[idx][0].unsqueeze(0).to("cuda:1", dtype=torch.float16)
    text_emb = text_embeds_cache[idx].to("cuda:1", dtype=torch.float16)

    x0 = torch.randn_like(x1)
    logit_t = torch.randn(1, device="cuda:1", dtype=torch.float16)
    t = torch.sigmoid(logit_t)
    xt = t * x1 + (1 - t) * x0
    v_target = x1 - x0

    v_pred = transformer(
        hidden_states=xt,
        timestep=t.expand(1),
        encoder_hidden_states=text_emb,
        return_dict=False,
    )[0]

    loss = torch.nn.functional.mse_loss(v_pred, v_target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())
    if step % 5 == 0:
        avg = np.mean(losses[-5:])
        print(f"  {step:4d} | {avg:.4f}")

print(f"\n  Loss trend: {losses[0]:.4f} -> {losses[-1]:.4f}")
print(f"  First 5 avg: {np.mean(losses[:5]):.4f}")
print(f"  Last 5 avg:  {np.mean(losses[-5:]):.4f}")

del transformer, optimizer
torch.cuda.empty_cache()
gc.collect()

print("\n" + "=" * 70)
print("  DEBUG COMPLETE")
print("=" * 70)
