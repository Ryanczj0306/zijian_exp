# CoT-Guided Video Generation — Dense CoT Reasoning + Training-Free Acceleration

## Project Objective

Verify that LLM Chain-of-Thought (CoT) reasoning — through dense causal prompting
and semantically-guided token pruning — significantly improves physics/causal
consistency and inference efficiency in modern DiT video models (Wan2.1-T2V-1.3B)
on consumer hardware (8GB VRAM).

Phase 1 tested four approaches (VChain LoRA, VAE-init, dense text, vanilla) and
empirically determined that **dense CoT prompting alone (Baseline B)** is the optimal
foundation on 1.3B/8GB. Phase 2 accelerates Baseline B via training-free token pruning.

## Architecture Overview

```
User Prompt
    │
    ▼
┌─────────────────────────────────────────────────┐
│  Stage A: Visual Thought Reasoning               │
│  Gemini 2.5 Flash → causal chain + consequences  │
│  Gemini Imagen 3.0 → 3-6 keyframe images         │
│  → 8×14 spatial importance maps (Phase 2)         │
└──────────────────┬──────────────────────────────┘
                   │
          ┌────────┴────────┐
          ▼                 ▼
   ┌─────────────┐  ┌──────────────────┐
   │ UMT5 Encode │  │ Pruning Engine   │
   │ concat_prompt│  │ (Phase 2, opt-in)│
   └──────┬──────┘  │ --enable-pruning  │
          │         └────────┬─────────┘
          ▼                  │
   ┌─────────────────────────┘
   │ Wan2.1-T2V-1.3B DiT
   │ 50 inference steps
   │ 81 frames @ 480×832
   └─────────────────────────
```

**Active pipeline = Baseline B**: Dense CoT prompt → vanilla Wan2.1 (no LoRA, no image injection).

## Tech Stack

- **Language**: Python 3.11
- **LLM API**: Google Gemini 2.5 Flash (CoT reasoning + structured JSON output)
- **Image Generation**: Gemini Imagen 3.0 (keyframe generation for visual thoughts)
- **Video Model**: Wan2.1-T2V-1.3B-Diffusers (fp16, sequential CPU offload)
- **Text Encoder**: UMT5EncoderModel (5.7B params, pre-encoded to disk, freed before inference)
- **LoRA**: HuggingFace PEFT — Phase 1 only (deprecated for active pipeline)
- **Token Pruning** (Phase 2): CoT-guided spatial importance maps + DiT self-attention hooks
- **Scheduler**: UniPCMultistepScheduler (50 inference steps)

## Hardware

- **GPU 0**: RTX 4060 (8GB VRAM) — primary inference (cuda:0)
- **GPU 1**: RTX 5060 (8GB VRAM) — backup (sm_120 Blackwell, compatibility TBD)
- **RAM**: 32GB, **Disk**: 2.4TB free

## Key References

- **VChain** (arXiv:2510.05094): Chain of Visual Thoughts — Stage A reasoning adopted; LoRA tuning tested in Phase 1 but found ineffective on 1.3B/8GB
- **VideoDirectorGPT** (arXiv:2309.15091): LLM-Guided Video Planning (spatial layout → importance maps)
- **LongLive** (arXiv:2509.22622): Efficient long video generation via KV-Recache (step-level temporal token sharing)
- **SparkVSR** (arXiv:2603.16864): Sparse Keyframe Propagation — inspires M2.3 frame-level K/V propagation

---

## Phase 1: VChain Replication ✅ COMPLETED

### Stage A: Visual Thought Reasoning (`src/llm_planner.py`)
- `_initial_reasoning()` → Gemini generates context frame, concise prompt, consequences
- `_generate_keyframe_image()` → Imagen 3.0 generates keyframe PNG
- `_predict_next_frame()` → Multimodal Gemini (text + images) predicts next keyframe
- Output: `ChainOfThoughts` with 3-6 `VisualThought` objects + `concat_prompt`
- Saved to: `outputs/visual_thoughts/<case_id>/<case_id>_chain.json`

### Stage B: Sparse Inference-Time Tuning (`scripts/run_case.py`)
- Pre-encode text embeddings via UMT5 → `outputs/text_embeds/<case_id>/`
- Pre-encode keyframe images via Wan VAE → latent cache (in-memory)
- LoRA training: rank=16, alpha=16, lr=1e-4, 500 steps, gradient checkpointing
- Flow-matching objective on random keyframe samples
- Checkpoint: `outputs/lora_checkpoints/<case_id>_lora/pytorch_lora_weights.safetensors`

### Stage C: Video Sampling (`scripts/step_c_generate.py`, `scripts/run_case.py`)
- Load Wan pipeline without text encoder (embeddings pre-encoded)
- Load LoRA weights (scale=0.3) for VChain mode
- Generate 81 frames at 480×832, 50 inference steps
- Output: `outputs/videos/<case_id>_<mode>.mp4`

### Test Cases (5 physics/causal scenarios)
1. `rock_feather` — Differential gravity (rock falls faster than feather)
2. `ice_melting` — Phase transition (solid → liquid, pooling)
3. `ball_bounce` — Elastic collision + rigid body destruction
4. `candle_wind` — Fluid dynamics (wind extinguishes flame)
5. `domino_chain` — Sequential chain reaction

---

## Phase 1.5: Ablation Matrix ✅ COMPLETED

### Problem: Compute Imbalance
VChain uses LLM + Imagen + LoRA training + LoRA inference (~75 min).
A single baseline using vanilla T2V (~5 min) is not a fair comparison.

### 4 Compute-Matched Conditions

| Condition | Prompt Source | LoRA | Image Anchor | Purpose |
|-----------|:---:|:---:|:---:|---|
| **Baseline A** (vanilla) | Short user prompt | ✗ | ✗ | Pure vanilla T2V lower bound |
| **Baseline B** (dense text) | CoT concat chain | ✗ | ✗ | Is dense prompting alone enough? |
| **Baseline C** (VAE-init) | CoT concat chain | ✗ | Frame 0 blended | Is the visual anchor enough? |
| **VChain** (full method) | CoT concat chain | ✔ | Via LoRA memory | Full pipeline (our method) |

### Baseline C Design: VAE-Init
Wan2.1-T2V-1.3B has `image_dim: None` — no native I2V cross-attention.
Official I2V models are 14B+ (impossible on 8GB VRAM).
Solution: **variance-preserving noise-blended latent initialization** (SDEdit principle):
```
z_unit = z_img / z_img.std()
z_noise[:,:,0] = alpha·z_unit + sqrt(1-alpha²)·noise   (alpha=0.6 default)
```

### Embedding Setup
- `prompt_embeds.pt` — concat chain prompt (Baselines B/C + VChain)
- `short_prompt_embeds.pt` — original user prompt (Baseline A only)
- `negative_prompt_embeds.pt` — empty string for CFG
- `keyframe_embeds.pt` — per-keyframe captions (LoRA training)

---

## Phase 1 Conclusion: The Dense Prompting Finding ✅

### Key Empirical Result
Full batch (5 cases × 4 conditions, 81 frames, 50 inference steps) completed.
**Human evaluation revealed Baseline B (dense CoT text only) significantly
outperformed VChain LoRA and Baseline C VAE-Init** in both visual quality
and physics accuracy.

### Root Cause Analysis
- **LoRA disruption**: On the 1.3B model with limited representational capacity,
  rank=16 LoRA with 500 training steps on 3-6 keyframes causes catastrophic
  interference with the pretrained flow-matching manifold. The model generates
  high temporal activity (large file sizes) but with artifacts and incoherence.
- **VAE-init manifold break**: Noise-blended latent initialization at frame 0
  creates a sharp distributional discontinuity that the denoiser cannot resolve
  cleanly, producing ghost artifacts and visual degradation.
- **Dense text sufficiency**: The CoT text chain already encodes sufficient causal
  and physical information. UMT5 (5.7B params) effectively conditions the DiT
  when given rich, structured prompts — no image injection needed.

### Strategic Decision
**Baseline B is the foundation for all Phase 2 acceleration work.**
LoRA and VAE-init code preserved as historical reference. These approaches may
be revisited on larger models (14B+) with more VRAM in future work.

Full results: `reports/phase1_full_batch_report.md`

---

## Phase 2: Training-Free Acceleration 🔧 IN PROGRESS

### Core Idea
Built on **Baseline B** (dense CoT prompting, no LoRA, no image injection).
The LLM's CoT output provides spatial importance maps as a free semantic prior
to prune/merge tokens in DiT self-attention layers during inference, and to
propagate cached K/V tensors across frames for static regions.

### M2.1: LLM Spatial Importance Maps ✅ IMPLEMENTED
- `SPATIAL_IMPORTANCE_PROMPT` added to `src/llm_planner.py`
- `_generate_importance_map()` → Gemini outputs 8×14 binary grid per keyframe
- `generate_importance_maps()` → batch-generates maps for all keyframes in a chain
- `SpatialImportanceMap` + `EntityRegion` schemas in `src/schemas.py`
- Standalone script: `scripts/step_generate_importance_maps.py`
- Gated behind `generate_maps=True` in `reason_visual_thoughts()` (Phase 1 unchanged)
- Maps consumed by both M2.2 (token pruning) and M2.3 (keyframe propagation)

### M2.2: Attention Interceptor ✅ SUBSTANTIALLY IMPLEMENTED
- `src/attention_pruning.py` — forward hooks on WanTransformer3DModel blocks
- Operates on **vanilla Wan2.1 + Baseline B embeddings** (no LoRA loaded)
- Token pruning in self-attention: merge/drop static tokens via mean-pooling
- Token scatter-back after attention for downstream layers
- Cross-attention EXCLUDED from pruning (all tokens need text conditioning)
- **Timestep-adaptive schedule** (from old M2.3) folded into `get_prune_ratio()`:
  - t > 0.7: 0% pruning (global composition phase)
  - 0.3 < t < 0.7: 40% pruning (mid refinement)
  - t < 0.3: 70% pruning (texture refinement)
- Three schedules: conservative / default / aggressive
- Remaining: integration testing with actual Baseline B generation

### M2.3: Sparse Keyframe Propagation (SparkVSR-inspired)
- For static tokens (importance map = 0), compute full K/V tensors **only at
  the 3-6 keyframe frame indices** (visual thought positions from Stage A)
- For intermediate frames between keyframes, **propagate/reuse K/V** from the
  nearest preceding keyframe's static tokens
- Dynamic tokens (importance map = 1): always compute fresh K/V at every frame
- Guarantees **zero background drift** for static regions and saves massive
  compute on the temporal dimension
- Extends existing `TemporalKVCache` (step-level, LongLive-inspired) to
  frame-level K/V propagation via new `KeyframeKVCache`
- SparkVSR mapping: HR keyframes = our keyframe positions; feature propagation
  = K/V propagation; non-interactive regions = our static tokens

### M2.4: Evaluation
- Compare: Baseline A / **Baseline B** / B+Pruning (cons/default/aggr) / B+Pruning+Propagation
- Metrics: wall-clock time, peak VRAM, temporal SSIM, CLIP score
- Hypothesis: ~2x speedup with negligible quality degradation on Baseline B
- Target: <2% quality loss on dynamic regions

### Design Principle
All Phase 2 code gated behind `--enable-pruning` flag.
Baseline B pipeline (the active foundation) remains fully functional without
Phase 2 dependencies. Phase 1 LoRA/VAE-init code preserved as historical reference.

---

## Project Structure

```
zijian_exp/
├── CLAUDE.md                          # This file
├── config.yaml                        # Model paths, hyperparameters
├── .env                               # API keys (gitignored)
├── requirements.txt
├── docs/
│   └── knowledge_base.md              # Reference papers summary
├── reports/
│   ├── baseline_design.md             # Ablation matrix + Phase 2 proposal
│   ├── phase1_m15_report.md           # Smoke test comparison report
│   └── phase1_full_batch_report.md    # Full batch results + pivot analysis
├── src/
│   ├── __init__.py
│   ├── schemas.py                     # Pydantic models (shared contract)
│   ├── llm_planner.py                 # Stage A: Gemini CoT + Imagen keyframes
│   │                                  #   + Phase 2: importance map generation
│   ├── pipeline.py                    # Orchestrator (legacy)
│   └── attention_pruning.py           # Phase 2: DiT token pruning + K/V propagation
├── scripts/
│   ├── run_case.py                    # All conditions (A/B/C/VChain) + Phase 2 pruning
│   ├── run_full_case.py               # Full pipeline: A → encode → generate → eval
│   ├── run_batch_full.py              # Batch runner for all 5 cases
│   ├── step_c_generate.py             # Standalone Stage C (4 modes + pruning)
│   ├── step_encode_texts.py           # Pre-encode UMT5 embeddings
│   ├── encode_short_prompts_all.py    # Batch encode short prompts
│   ├── step_generate_importance_maps.py # Phase 2 M2.1 standalone
│   └── extract_and_eval.py            # Frame extraction + metrics
├── outputs/
│   ├── visual_thoughts/<case>/        # chain.json + keyframe PNGs
│   ├── text_embeds/<case>/            # Pre-encoded embeddings (.pt)
│   ├── lora_checkpoints/<case>_lora/  # LoRA weights (Phase 1, historical)
│   ├── videos/                        # Generated .mp4 files
│   └── eval/<case>/                   # Status JSONs + logs
└── experiment_plan.md                 # Detailed milestone plan
```

---

## Milestones Summary

### Phase 1 (COMPLETED — Baseline B is the winner)
- [x] M1.1: Wan model download + basic T2V generation
- [x] M1.2: Visual Thought Reasoning (Gemini CoT + Imagen)
- [x] M1.3: Sparse Inference-Time Tuning (LoRA flow-matching)
- [x] M1.4: LoRA-loaded video sampling
- [x] M1.5: Smoke test validation (5 cases)
- [x] M1.6: Stronger baselines (A/B/C conditions)
- [x] M1.7: Full batch + human evaluation — concluded (see Phase 1 Conclusion)

### Phase 2 (IN PROGRESS — Training-Free Acceleration on Baseline B)
- [x] M2.1: LLM Spatial Importance Maps (1 day)
- [~] M2.2: Attention Interceptor + Timestep Schedule (3-4 days) — substantially implemented
- [ ] M2.3: Sparse Keyframe Propagation (2 days)
- [ ] M2.4: Evaluation — Baseline B vs B+Pruning vs B+Pruning+Propagation (2 days)
- [ ] M2.5: Integration + paper-ready pipeline (1 day)
