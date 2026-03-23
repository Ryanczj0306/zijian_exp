"""Run a complete NEW case from scratch: Stage A + encode texts + Stage B + C.

Usage:
  python run_full_case.py ice_melting "An ice cube melting on a hot metal surface" --smoke
  python run_full_case.py ball_bounce "A rubber ball bounces off a wall and hits a glass" --smoke
"""
import sys, os, gc, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
import yaml

ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent

def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("prompt", help="Text prompt for the video")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-stage-a", action="store_true", help="Skip Stage A if chain.json exists")
    parser.add_argument("--skip-encode", action="store_true", help="Skip encoding if embeds exist")
    parser.add_argument("--baselines", default="b",
                        help="Which baselines to run: 'a,b,c' or 'all'. Default: 'b'")
    parser.add_argument("--init-strength", type=float, default=0.6,
                        help="Baseline C: image init strength (0=noise, 1=image)")
    args = parser.parse_args()

    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    status_dir = ROOT / "outputs" / "eval" / args.case_id
    status_dir.mkdir(parents=True, exist_ok=True)
    log_path = status_dir / ("smoke_log.txt" if args.smoke else "full_run_log.txt")

    # Tee output to log file
    import io
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, s):
            for f in self.files:
                f.write(s)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()
        def isatty(self):
            return False
    log_file = open(str(log_path), "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    log(f"{'='*60}")
    log(f"FULL CASE: {args.case_id} ({'SMOKE' if args.smoke else 'FULL'})")
    log(f"Prompt: {args.prompt}")
    log(f"{'='*60}")

    # ═══════════════════════════════════════════════════════════
    # STAGE A: Visual Thought Reasoning (Gemini CoT + Imagen)
    # ═══════════════════════════════════════════════════════════
    chain_dir = ROOT / "outputs" / "visual_thoughts" / args.case_id
    chain_path = chain_dir / f"{args.case_id}_chain.json"

    if args.skip_stage_a and chain_path.exists():
        log("[STAGE A] Skipping (chain.json exists)")
    else:
        log("[STAGE A] Visual Thought Reasoning...")
        t0 = time.time()
        from src.llm_planner import reason_visual_thoughts
        chain_result = reason_visual_thoughts(
            user_prompt=args.prompt,
            config=config,
            name=args.case_id,
        )
        elapsed_a = round(time.time() - t0)
        log(f"[STAGE A] DONE in {elapsed_a}s")
        log(f"  Keyframes: {len(chain_result.visual_thoughts)}")
        log(f"  Concat prompt: {chain_result.concat_prompt[:120]}...")

        (status_dir / "stage_a_done.json").write_text(json.dumps({
            "case_id": args.case_id, "stage": "A",
            "status": "completed",
            "num_keyframes": len(chain_result.visual_thoughts),
            "elapsed_seconds": elapsed_a,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2))

    # ═══════════════════════════════════════════════════════════
    # ENCODE: Pre-encode text embeddings
    # ═══════════════════════════════════════════════════════════
    embed_dir = ROOT / "outputs" / "text_embeds" / args.case_id

    if args.skip_encode and (embed_dir / "prompt_embeds.pt").exists():
        log("[ENCODE] Skipping (embeddings exist)")
    else:
        log("[ENCODE] Loading text encoder...")
        t0 = time.time()
        import torch

        # Load chain data
        chain_data = json.loads(chain_path.read_text())
        concat_prompt = chain_data["concat_prompt"]
        visual_thoughts = chain_data["visual_thoughts"]

        # Load text encoder
        from transformers import AutoTokenizer, UMT5EncoderModel
        model_id = config["video"]["base_model"]
        hf_token = os.getenv("HF_TOKEN")

        log("  Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", token=hf_token)
        log("  Loading text encoder (UMT5EncoderModel)...")
        text_encoder = UMT5EncoderModel.from_pretrained(
            model_id, subfolder="text_encoder", token=hf_token,
            torch_dtype=torch.float16, low_cpu_mem_usage=True)
        text_encoder = text_encoder.eval()
        log(f"  Text encoder loaded on CPU ({sum(p.numel() for p in text_encoder.parameters())/1e9:.1f}B params)")

        # Try prompt_clean from diffusers
        try:
            from diffusers.pipelines.wan.pipeline_wan import prompt_clean
        except ImportError:
            prompt_clean = lambda x: x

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

        embed_dir.mkdir(parents=True, exist_ok=True)

        # Encode concat prompt
        log(f"  Encoding concat_prompt...")
        prompt_embeds = encode_single(concat_prompt)
        torch.save(prompt_embeds, embed_dir / "prompt_embeds.pt")
        log(f"  Saved prompt_embeds: {prompt_embeds.shape}")

        # Encode negative prompt
        neg_embeds = encode_single("")
        torch.save(neg_embeds, embed_dir / "negative_prompt_embeds.pt")
        log(f"  Saved negative_prompt_embeds")

        # Encode short user prompt (for Baseline A — vanilla T2V)
        user_prompt = chain_data.get("user_prompt", args.prompt)
        log(f"  Encoding short user prompt for Baseline A...")
        short_embeds = encode_single(user_prompt)
        torch.save(short_embeds, embed_dir / "short_prompt_embeds.pt")
        log(f"  Saved short_prompt_embeds: {short_embeds.shape} ('{user_prompt[:80]}...')")

        # Encode keyframe captions
        kf_embeds = []
        for vt in visual_thoughts:
            caption = vt.get("concise_caption", "") if (vt["index"] == 0 and vt.get("concise_caption")) else vt["caption"]
            emb = encode_single(caption)
            kf_embeds.append(emb)
            log(f"  Keyframe {vt['index']}: encoded")
        torch.save(kf_embeds, embed_dir / "keyframe_embeds.pt")

        elapsed_enc = round(time.time() - t0)
        log(f"[ENCODE] DONE in {elapsed_enc}s — {len(kf_embeds)} keyframe + prompt + neg embeddings")

        # Free text encoder
        del text_encoder, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════
    # STAGE B + C: LoRA Training + Video Generation
    # ═══════════════════════════════════════════════════════════
    log("[STAGE B+C] Launching run_case.py...")
    import subprocess
    cmd = [
        sys.executable, str(ROOT / "scripts" / "run_case.py"),
        args.case_id, "--seed", str(args.seed),
        "--baselines", args.baselines,
        "--init-strength", str(args.init_strength),
    ]
    if args.smoke:
        cmd.append("--smoke")

    proc = subprocess.run(cmd, capture_output=False)

    if proc.returncode != 0:
        log(f"[ERROR] run_case.py exited with code {proc.returncode}")
    else:
        log("[STAGE B+C] DONE")

    # ═══════════════════════════════════════════════════════════
    # EVAL: Extract frames and compute metrics
    # ═══════════════════════════════════════════════════════════
    log("[EVAL] Running extract_and_eval.py...")
    eval_cmd = [sys.executable, str(ROOT / "scripts" / "extract_and_eval.py"), args.case_id]
    subprocess.run(eval_cmd, capture_output=False)

    log(f"\n{'='*60}")
    log(f"FULL CASE {args.case_id} COMPLETE")
    log(f"{'='*60}")

    log_file.close()

if __name__ == "__main__":
    main()
