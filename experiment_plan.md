# Experiment Plan: CoT-Guided Video Generation — Dense Reasoning + Training-Free Acceleration

## Phase 1: VChain Replication ✅ COMPLETED

Replicated the VChain pipeline (arXiv:2510.05094) on our hardware using Gemini as the reasoning LLM instead of GPT-4o. **Outcome**: LoRA tuning degraded quality on 1.3B/8GB; Stage A CoT reasoning (adopted as Baseline B) proved to be the optimal pipeline. See "Phase 1 Conclusion" below.

### Why VChain Was Tested First
- Uses **exactly Wan2.1-T2V-1.3B** — same model we have
- Paper provides detailed hyperparameters: LoRA rank=16, alpha=16, lr=1e-4
- Clear 3-stage pipeline with measurable results
- Original paper: Physics/Commonsense/Causal reasoning scores ~32% → ~60% (on A100, 80GB)

### VChain Pipeline Overview (as tested)

```
Stage A: Visual Thought Reasoning  ← ADOPTED as Baseline B's prompt source
  User Prompt → Gemini reasoning → consequences + keyframe descriptions
  → Image generation → Chain of Visual Thoughts (3-6 keyframe images)

Stage B: Sparse Inference-Time Tuning  ← DEPRECATED (disrupts manifold on 1.3B)
  Keyframe images + captions → LoRA fine-tune Wan2.1 DiT (per-prompt, at inference time)
  Hyperparams: rank=16, alpha=16, lr=1e-4, ~5 min on A100 (longer on RTX 4060)

Stage C: Video Sampling
  Concatenated textual chain → fine-tuned Wan2.1 → output video
```

### Adaptation from Original Paper

| Component | VChain (Original) | Our Replication |
|---|---|---|
| Reasoning LLM | GPT-4o (chat) | Gemini 2.5 Flash |
| Image Generation | gpt-image-1 (API) | Gemini Imagen / Stable Diffusion (local) |
| Image Editing | gpt-image-1 (edit API) | Gemini Imagen / img2img (local) |
| Video Generator | Wan2.1-T2V-1.3B (A100, 80GB) | Wan2.1-T2V-1.3B (RTX 4060, 8GB) |
| LoRA Training | ~5 min on A100 | ~15-20 min on RTX 4060 (estimated) |

### Key Challenge: Image Generation for Visual Thoughts

VChain uses `gpt-image-1` (OpenAI's DALL-E successor) for keyframe generation. We need an alternative:

**Option 1 (Recommended): Gemini Imagen API**
- Google's `imagen-3.0-generate-002` via the same `google-genai` SDK
- Supports text-to-image generation
- For image editing (subsequent keyframes), use `imagen-3.0-edit-001`
- Pros: Single API, good quality, consistent with our Gemini stack
- Cons: API cost per image, editing capabilities may differ from gpt-image-1

**Option 2: Local Stable Diffusion**
- Use a small SD model (e.g., SD-Turbo or SDXL-Turbo) for keyframe generation
- For editing, use img2img pipeline
- Pros: Free, local, no API dependency
- Cons: Quality may be lower, adds GPU memory pressure

**Option 3: Hybrid**
- Use Gemini Imagen for initial frame (highest quality matters most)
- Use local SD for subsequent edits (save API cost)

---

## Detailed Code Modifications for Phase 1 (Historical Reference)

### 1. `src/schemas.py` — New Pydantic Models

Add VChain-specific schemas alongside existing ones:

```python
class VisualThought(BaseModel):
    """A single keyframe in the Chain of Visual Thoughts."""
    index: int                    # 0-based position in chain
    caption: str                  # Textual thought (used for LoRA training)
    concise_caption: str          # Short version (only for first frame)
    image_path: str               # Path to generated keyframe image
    is_terminal: bool             # Whether this is the last keyframe

class ChainOfThoughts(BaseModel):
    """Complete output from Visual Thought Reasoning."""
    user_prompt: str              # Original user prompt
    consequences: str             # Inferred causal chain (text)
    visual_thoughts: list[VisualThought]  # 3-6 keyframe image+caption pairs
    concat_prompt: str            # All textual thoughts joined with "Then"
```

### 2. `src/llm_planner.py` — Visual Thought Reasoning (Stage A)

**Current state**: Generates structured JSON storyboard with bounding boxes.
**New addition**: Add VChain-style reasoning that generates causal chains + keyframe images.

#### New function: `reason_visual_thoughts(user_prompt) -> ChainOfThoughts`

**Step A1: Initial Reasoning** (Gemini chat)
- Input: User prompt
- System prompt (adapted from VChain Figure 7):
  - Infer objects, spatial relationships, camera perspective
  - Generate "Context Frame" — detailed description of the initial scene state (BEFORE any action)
  - Generate "Concise Prompt" — one-sentence summary
  - Generate "Consequences" — causal chain of physical outcomes
- Output: `context_frame_desc`, `concise_prompt`, `consequences`

**Step A2: Generate First Keyframe Image**
- Input: `context_frame_desc`
- Call Gemini Imagen API: `client.models.generate_images(model='imagen-3.0-generate-002', prompt=context_frame_desc)`
- Save image to `outputs/visual_thoughts/{name}_0.png`
- Record: `VisualThought(index=0, caption=concise_prompt, image_path=..., is_terminal=False)`

**Step A3: Iteratively Generate Subsequent Keyframes** (loop until terminal)
- Input: All previous keyframe images (stitched into composite), user prompt, consequences
- System prompt (adapted from VChain Figure 8):
  - Predict the next key moment (start/peak/end/consequence of an event)
  - Must describe a still image, not motion
  - Return: editing instruction + is_terminal flag
- Generate image: Use Gemini Imagen edit API (or generate from scratch with detailed prompt)
- Append to chain
- Typically produces 3-6 keyframes total

**Step A4: Build Concatenated Prompt**
- Join all textual thoughts: `txt0 + " Then " + txt1 + " Then " + txt2 + ...`
- This becomes the inference-time prompt for video sampling

#### Changes to existing code:
- Keep `plan()` function for Phase 2 compatibility
- Add `reason_visual_thoughts()` as a new entry point
- Share the same config loading and Gemini client setup

### 3. `src/condition_adapter.py` — Sparse Inference-Time Tuning (Stage B)

**Current state**: Interpolates bounding boxes and renders condition frames for ControlNet.
**Complete rewrite for VChain**: Becomes the LoRA training module.

#### New function: `sparse_tune(chain: ChainOfThoughts, config) -> str` (returns LoRA checkpoint path)

**Step B1: Prepare Training Data**
- Load each keyframe image from `chain.visual_thoughts[i].image_path`
- Encode through Wan-VAE: `vae.encode(image_tensor)` → latent `x1`
- Pair with caption: `(x1_i, caption_i)` for i in range(N)
- First image paired with `concise_caption`, rest with `caption`

**Step B2: Set Up LoRA**
- Load Wan2.1 transformer
- Inject LoRA adapters into all attention layers (Q, K, V, O projections)
- Hyperparameters from paper:
  - `lora_rank = 16`
  - `lora_alpha = 16`
  - `learning_rate = 1e-4`
  - Optimizer: AdamW
- Use `peft` library (HuggingFace) for LoRA injection

**Step B3: Training Loop**
- For each training step:
  - Sample random keyframe pair `(x1, caption)` from the N pairs
  - Sample timestep `t` from logit-normal distribution
  - Compute noised latent: `xt = t * x1 + (1-t) * x0` where `x0 ~ N(0,I)`
  - Predict velocity: `v_pred = model(xt, t, text_embed(caption))`
  - Loss: `MSE(v_pred, x1 - x0)` (flow matching objective)
  - Backprop through LoRA parameters only
- Training details:
  - ~500-1000 steps (to be tuned; VChain does ~5 min on A100)
  - Batch size 1 (single image per step, memory constraint)
  - On RTX 4060 (8GB): Need aggressive memory optimization
    - Use gradient checkpointing
    - Use mixed precision (fp16/bf16)
    - May need to offload optimizer states to CPU

**Step B4: Save LoRA Checkpoint**
- Save only LoRA weights to `outputs/lora_checkpoints/{name}/`
- Typically ~30-50MB (vs 2.6GB full model)

#### Memory Estimation for RTX 4060 (8GB):
- Wan2.1-1.3B model weights (fp16): ~2.6GB
- LoRA parameters (rank 16): ~30MB
- Single image latent + gradients: ~500MB
- Optimizer states (AdamW, 2x LoRA params): ~60MB
- Activations for backprop: ~2-3GB (with gradient checkpointing)
- **Total: ~5-6GB** — should fit in 8GB with cpu_offload for non-active components

### 4. `src/wan_generator.py` — Video Sampling with LoRA (Stage C)

**Current state**: Basic text-to-video generation with optional ControlNet.
**New addition**: Load LoRA checkpoint and generate with concatenated textual chain.

#### New function: `generate_with_lora(chain: ChainOfThoughts, lora_path: str, config) -> Path`

**Step C1: Load Base Pipeline + LoRA**
- Load Wan2.1-T2V-1.3B as before (with cpu_offload)
- Load LoRA weights: `pipe.load_lora_weights(lora_path)`
- The LoRA adapters are applied on top of the frozen base model

**Step C2: Generate Video**
- Input prompt: `chain.concat_prompt` (the concatenated textual chain)
- Standard generation parameters from config (480x832, 81 frames, 50 steps)
- The LoRA-tuned model should now be biased toward generating the causal sequence

**Step C3: Cleanup**
- Unload LoRA: `pipe.unload_lora_weights()`
- Delete LoRA checkpoint (optional, per-prompt tuning is ephemeral)

#### Changes to existing code:
- Keep `generate()` for baseline comparisons
- Add `generate_with_lora()` as new entry point
- Both share `build_pipeline()`

### 5. `src/pipeline.py` — Updated Orchestrator

```
VChain Pipeline:
  user_prompt
    → llm_planner.reason_visual_thoughts(prompt)     # Stage A
    → ChainOfThoughts
    → condition_adapter.sparse_tune(chain)             # Stage B
    → lora_path
    → wan_generator.generate_with_lora(chain, lora)   # Stage C
    → output_video.mp4
```

### 6. New Dependencies

Add to `requirements.txt`:
```
peft>=0.15.0          # HuggingFace LoRA library
```

### 7. Config Additions (`config.yaml`)

```yaml
# VChain settings
vchain:
  # Image generation for visual thoughts
  imagen_model: "imagen-3.0-generate-002"
  # LoRA training
  lora_rank: 16
  lora_alpha: 16
  learning_rate: 1.0e-4
  train_steps: 500          # Tune based on convergence
  gradient_checkpointing: true
  mixed_precision: "fp16"
  # Paths
  visual_thoughts_dir: "outputs/visual_thoughts"
  lora_checkpoints_dir: "outputs/lora_checkpoints"
```

---

## Phase 1 Milestones (All Completed)

- [x] **M1.1**: Verify Wan model download + basic T2V generation works
- [x] **M1.2**: Implement Visual Thought Reasoning (llm_planner.py additions)
  - Gemini 2.5 Flash reasoning + Imagen 3.0 keyframe generation
  - 5 test cases: rock_feather, ice_melting, ball_bounce, candle_wind, domino_chain
- [x] **M1.3**: Implement Sparse Inference-Time Tuning (LoRA training loop)
  - Flow-matching loss: `xt = t*x1 + (1-t)*x0`, velocity target `v = x1 - x0`
  - rank=16, alpha=16, lr=1e-4, 500 steps, gradient checkpointing
- [x] **M1.4**: Implement LoRA-loaded video sampling (Stage C)
  - Text embeddings pre-encoded (UMT5 freed before inference)
  - LoRA scale=0.3, UniPC scheduler
- [x] **M1.5**: End-to-end pipeline + smoke test validation
  - All 5 cases pass smoke tests (17 frames, 20 train steps, 10 infer steps)
- [x] **M1.6**: Stronger baselines for fair ablation
  - [x] Baseline A: vanilla T2V with short user prompt (no CoT, no LoRA)
  - [x] Baseline B: dense prompting with concat CoT chain (no LoRA)
  - [x] Baseline C: VAE-init with first keyframe latent blended at frame 0 (no LoRA)
  - [x] Full runs (81 frames, 500 train, 50 infer) for all 5 cases × 4 conditions
- [x] **M1.7**: Full batch + human evaluation — concluded (see Phase 1 Conclusion below)

---

## Phase 1 Conclusion: Empirical Finding and Strategic Pivot

### Full Batch Results (5 cases × 4 conditions)
Full batch report: `reports/phase1_full_batch_report.md`

File-size metrics showed consistent A < B < C < VChain ordering (larger = more temporal
activity). However, **human visual evaluation revealed Baseline B (dense CoT text only)
produced the best physics accuracy and visual coherence**:
- VChain LoRA produced high temporal activity but with artifacts, flickering, and loss
  of object coherence — the LoRA disrupted the pretrained manifold
- Baseline C VAE-init produced visible discontinuities and ghost artifacts at frame 0
- Baseline B maintained clean, physically plausible generation guided purely by rich text

### Root Cause Analysis
1. **Model capacity limitation**: Wan2.1-T2V-1.3B has limited representational headroom;
   LoRA rank=16 with only 3-6 keyframe images and 500 steps is insufficient to properly
   encode keyframe semantics without catastrophic interference
2. **Multiple training bugs found and fixed** (timestep range 0-1 vs 0-1000, velocity
   direction reversal, missing VAE latent normalization) — but fundamental capacity
   limitation remains even after fixes
3. **VAE-init manifold break**: Noise-blended latent initialization creates a sharp
   distributional discontinuity at frame 0 that the denoiser cannot resolve cleanly
4. **Dense text sufficiency**: UMT5 (5.7B params) effectively conditions the 1.3B DiT
   when given rich CoT-structured prompts — image injection is unnecessary

### Strategic Decision
**Baseline B is the optimal pipeline on Wan2.1-T2V-1.3B with 8GB VRAM.**
Phase 2 builds Training-Free acceleration on top of Baseline B.
LoRA and VAE-init approaches preserved as historical reference; may be revisited
on larger models (14B+) with more VRAM in future work.

---

## Phase 1.5: Ablation Design (Compute-Fair Baselines)

### Problem: Compute Imbalance
VChain uses: LLM reasoning + Imagen keyframes + LoRA training + LoRA-loaded inference (~75 min).
Old baseline: same concat_prompt + vanilla inference (~5 min).
Reviewers will reject this as an unfair comparison.

### Ablation Matrix (4 Conditions)

| Condition | Prompt Source | LoRA | Image Anchor | Isolates |
|-----------|:---:|:---:|:---:|---|
| **Baseline A** (vanilla) | Short user prompt | - | - | Pure vanilla T2V lower bound |
| **Baseline B** (dense text) | CoT concat chain | - | - | Is dense prompting enough? |
| **Baseline C** (VAE-init) | CoT concat chain | - | Frame 0 blended | Is the visual anchor enough? |
| **VChain** (full method) | CoT concat chain | LoRA (rank=16) | Via LoRA memory | Full pipeline |

### Baseline C: VAE-Init Design
Wan2.1-T2V-1.3B has `image_dim: None` — no CLIP cross-attention for native I2V.
Official I2V models are 14B+ (impossible on 8GB VRAM). Solution: **noise-blended latent initialization**.

```
1. Encode first keyframe → VAE → z_img [1, 16, 1, H/8, W/8]
2. Generate noise z_noise [1, 16, F, H/8, W/8]
3. Blend frame 0: z_noise[:,:,0] = (1-σ)*z_noise[:,:,0] + σ*z_img  (σ=0.6)
4. Run normal denoising — model "extends" from initialized frame 0
```

Same principle as SDEdit/img2img. No architectural changes needed.

---

## Phase 2: Training-Free Acceleration (CoT-Guided Token Pruning)

### Motivation
Wan2.1 DiT processes every spatial token equally in self-attention, but the LLM's CoT
output already knows *which regions matter* (entities, interactions) and *which are static
background*. Built on **Baseline B** (the empirically validated best pipeline), we exploit
this asymmetry to accelerate inference without quality loss on semantically important regions.

### Architecture: Training-Free Acceleration on Baseline B

```
User Prompt
    │
    ▼
┌─────────────────────────────────────────────────┐
│  Stage A (Extended)                              │
│  Gemini CoT Reasoning → concat_prompt            │
│  + Spatial Importance Maps (8×14 grid)           │
│  + Keyframe frame indices (for M2.3)             │
└──────────────────┬──────────────────────────────┘
                   │
          ┌────────┴────────┐
          ▼                 ▼
   ┌─────────────┐  ┌──────────────────┐
   │ UMT5 Encode │  │ Pruning Engine   │
   │ concat_prompt│  │ (opt-in)         │
   └──────┬──────┘  │ attention_pruning │
          │         │ + keyframe K/V    │
          ▼         └────────┬─────────┘
   ┌─────────────────────────┘
   │ Wan2.1-T2V-1.3B DiT (vanilla, no LoRA)
   │ Baseline B embeddings, 50 steps
   └─────────────────────────
```

**No LoRA, no image injection.** Active pipeline = Baseline B + optional pruning.

### Design Principle: Phase 2 as Optional Extension
All Phase 2 code is gated behind `--enable-pruning` flag. Baseline B pipeline remains
fully functional without any Phase 2 dependencies.

```python
# run_case.py / step_c_generate.py
parser.add_argument("--enable-pruning", action="store_true")
parser.add_argument("--pruning-config", default="default")

# In generation:
if args.enable_pruning:
    from src.attention_pruning import install_pruning_hooks
    install_pruning_hooks(pipe.transformer, importance_map, config)
```

---

### M2.1: LLM Spatial Importance Maps (`src/llm_planner.py` extension)

**Goal**: Extend Stage A to output per-keyframe spatial importance grids alongside
the existing causal chain.

**Schema Addition** (`src/schemas.py`):
```python
class SpatialImportanceMap(BaseModel):
    """Coarse grid marking dynamic vs static regions."""
    keyframe_index: int
    grid_h: int = 8           # Matches Wan latent spatial dim (480/8/8=7.5≈8)
    grid_w: int = 14          # Matches Wan latent spatial dim (832/8/8=13≈14)
    cells: list[list[str]]    # "dynamic" | "semi_static" | "static"
    entity_regions: dict[str, list[tuple[int,int]]]  # entity_id → list of (row,col)
```

**Prompt Engineering**:
- Instruct Gemini to output an 8×14 ASCII grid per keyframe
- Each cell labeled: `D` (dynamic — entities, interactions, motion), `S` (semi-static —
  slow-changing background like water pooling), `.` (static — walls, sky, table)
- Entity bounding boxes mapped to grid coordinates
- ~50 extra tokens per keyframe, negligible cost

**Interpolation**: Between keyframes, linearly interpolate importance maps across frames
(dynamic regions may shift position over time).

**Deliverable**: `importance_maps.pt` saved alongside text embeddings.

**Estimated effort**: 1 day (prompt engineering + schema + interpolation)

---

### M2.2: Attention Interceptor (`src/attention_pruning.py`) — SUBSTANTIALLY IMPLEMENTED

**Goal**: Hook into Wan DiT's transformer blocks to apply token-level pruning at inference.
**Operates on**: Vanilla Wan2.1 + Baseline B embeddings (no LoRA loaded).

**Current implementation** (`src/attention_pruning.py`, ~696 lines):
- `PruningEngine` class with `install()` / `remove()` / `set_timestep()` methods
- Forward pre-hook on `attn1` (self-attention): merge static tokens via mean-pooling
- Forward hook on `attn1`: scatter pruned output back to full sequence
- `build_token_mask()`: converts 8×14 importance maps to per-token boolean mask
- `merge_static_tokens()` / `scatter_back()`: core pruning/unpruning functions
- `prune_rotary_emb()`: prunes RoPE to match pruned sequence length
- Cross-attention (`attn2`) completely excluded from pruning
- **Timestep-adaptive schedule** (folded from old M2.3) via `get_prune_ratio()`:
  - t > 0.7: 0% pruning (global composition)
  - 0.3 < t < 0.7: 40% pruning (mid refinement)
  - t < 0.3: 70% pruning (texture refinement)
- Three configurable schedules: `conservative` / `default` / `aggressive`
- Public API: `install_pruning_hooks()`, `remove_pruning_hooks()`, `compute_token_dimensions()`

**Wan DiT specifics** (from `WanTransformer3DModel`):
- 40 transformer blocks, each with `attn1` (self-attn) + `attn2` (cross-attn) + FFN
- Unified 3D attention on flattened F×H×W tokens
- Patch size: (1, 2, 2) — temporal=1, spatial=2×2
- Token grid for 81 frames at 480×832: 21 × 30 × 52 = 32,760 tokens

**Remaining work**: Integration testing with actual Baseline B generation, verifying
hook compatibility with sequential CPU offload.

**Estimated effort**: 1-2 days (testing + debugging)

---

### M2.3: Sparse Keyframe Propagation (SparkVSR-inspired)

**Goal**: For static spatial regions, avoid redundant K/V computation at every frame
by propagating cached K/V from keyframe positions.

**Design**:
- The 3-6 keyframe indices from Stage A map to specific latent frame indices
  (e.g., if 5 keyframes across 21 latent frames, indices might be [0, 5, 10, 15, 20])
- **At keyframe frames**: compute full K/V for ALL tokens (both dynamic and static)
- **At intermediate frames**: for static tokens (importance map = 0), reuse K/V from
  the nearest preceding keyframe frame. For dynamic tokens, always compute fresh K/V.
- This is a structured sparse attention pattern, not an approximation — the semantic
  guarantee is that static regions don't change between keyframes

**SparkVSR Mapping**:
| SparkVSR Concept | Our M2.3 Equivalent |
|---|---|
| HR keyframes | Visual Thought keyframe frame indices |
| Feature propagation to neighbors | K/V cache propagation to intermediate frames |
| Non-interactive regions | Static tokens (importance map = 0) |
| Interactive regions (always compute) | Dynamic tokens (importance map = 1) |

**Relationship to existing code**:
- `TemporalKVCache` in `attention_pruning.py` (lines 343-385) caches K/V across
  **denoising steps** (t dimension) — this is LongLive-inspired
- M2.3 adds `KeyframeKVCache` that caches across **frames** (f dimension) within
  a single denoising step at keyframe boundaries
- These are complementary and can be stacked for maximum speedup

**Ablation Grid**:
| Configuration | Est. Speedup | Quality Risk |
|---|:---:|---|
| Pruning only (conservative) | 1.3x | Minimal |
| Pruning only (default) | 2.0x | Low |
| Pruning + Keyframe Propagation | 2.5x | Low |
| Pruning (aggressive) + Propagation | 3.0x | Medium |

**Deliverable**: `KeyframeKVCache` class integrated into `src/attention_pruning.py`,
activated via `--keyframe-propagation` flag.

**Estimated effort**: 2 days (cache design + frame index mapping + testing)

---

### M2.4: Evaluation — Speed / VRAM / Quality

**Goal**: Rigorously compare Baseline B (unpruned) against Baseline B + Phase 2 acceleration.

**Metrics**:
1. **Wall-clock time**: Per-step latency and total generation time
2. **Peak VRAM**: `torch.cuda.max_memory_allocated()` during generation
3. **Video quality**: Same metrics as Phase 1 evaluation
   - Temporal consistency (frame-to-frame SSIM)
   - CLIP score (text-video alignment)
   - Human preference (side-by-side comparison)
4. **Pruning statistics**: Actual % of tokens pruned per step, per block

**Comparison Matrix**:
| Condition | LoRA | Pruning | Propagation | Expected Time | Expected Quality |
|-----------|:---:|:---:|:---:|:---:|---|
| Baseline A (vanilla) | - | - | - | ~28 min | Lower bound |
| **Baseline B (dense CoT)** | - | - | - | ~28 min | **Best quality (established)** |
| B + Pruning (conservative) | - | 1.3x | - | ~22 min | Near-identical to B |
| B + Pruning (default) | - | 2.0x | - | ~14 min | Slight quality trade |
| B + Pruning + Propagation | - | 2.0x | + | ~12 min | Near-identical to default |

**Key hypothesis**: Default pruning on Baseline B achieves ~2x speedup with negligible
quality degradation, because the CoT importance maps accurately identify static regions
whose tokens produce redundant attention patterns that can be safely merged.

**Deliverable**: `scripts/eval_pruning.py` — automated benchmark comparing all conditions.

**Estimated effort**: 2 days (benchmark harness + analysis)

---

### M2.5: Integration & Paper-Ready Pipeline

**Goal**: Clean integration of Training-Free acceleration into the Baseline B pipeline.

**CLI interface**:
```bash
# Baseline B generation (default active pipeline):
python run_case.py rock_feather --baselines b

# Phase 2 (opt-in pruning):
python run_case.py rock_feather --baselines b --enable-pruning
python run_case.py rock_feather --baselines b --enable-pruning --pruning-schedule aggressive
python run_case.py rock_feather --baselines b --enable-pruning --keyframe-propagation
```

**Files modified** (all backward-compatible):
- `run_case.py` — `--enable-pruning`, `--pruning-schedule`, `--keyframe-propagation` flags
- `step_c_generate.py` — conditionally import and install pruning hooks
- `config.yaml` — add `pruning:` section (disabled by default)

**Existing files**:
- `src/attention_pruning.py` — core pruning engine (M2.2 implemented, M2.3 to be added)
- `scripts/eval_pruning.py` — benchmark automation (to be created)

**Estimated effort**: 1 day (wiring + testing)

---

### Phase 2 Timeline (Estimated)

| Milestone | Days | Depends On |
|---|:---:|---|
| M2.1: Spatial Importance Maps | 1 | Phase 1 complete | ✅ Done |
| M2.2: Attention Interceptor + Timestep Schedule | 1-2 | M2.1 | ~90% implemented |
| M2.3: Sparse Keyframe Propagation | 2 | M2.2 | Not started |
| M2.4: Evaluation (Baseline B vs B+Pruning) | 2 | M2.3 | Not started |
| M2.5: Integration | 1 | M2.4 | Not started |
| **Total** | **7-8 days** | | |

### Unique Academic Contribution
Unlike generic token pruning methods (ToMe, FastViT, etc.), our approach is
**semantically guided by the LLM's causal reasoning chain**. The LLM knows what
matters because it *planned the scene* — this is a free semantic prior unavailable
to the diffusion model alone. This positions the work as a novel intersection of
LLM planning + efficient diffusion inference, rather than yet another token merging paper.

---

## Phase 3: SparkVSR-guided Post-Processing Upscaling (Future)

Once Phase 2 delivers an efficient Baseline B + Pruning pipeline at 480p:

### Concept
Use SparkVSR's sparse keyframe propagation paradigm for post-processing upscaling:
1. Generate 480p video via Baseline B + Phase 2 acceleration (~12-14 min)
2. Use the original Gemini Imagen keyframes (already high-res) as sparse HR anchors
3. Apply SparkVSR-style propagation: upscale only at keyframe positions, propagate
   HR features to intermediate frames
4. Output: 1080p video with keyframe-anchored quality

### Why This Approach
- Wan2.1-T2V-1.3B generates at 480p (hardware limit)
- Gemini Imagen keyframes are already high quality — free HR anchors
- SparkVSR proves sparse keyframe propagation works for video enhancement
- No retraining needed — purely post-processing pipeline

### Required Components (deferred)
- SparkVSR or similar video SR model compatible with sparse keyframe input
- Keyframe alignment: map Stage A keyframe positions to video frame indices
- Quality evaluation: compare naive upscaling vs keyframe-guided upscaling

---

## Hardware Considerations

| Stage | GPU Memory | Time (est. RTX 4060) |
|---|---|---|
| Visual Thought Reasoning | CPU only (API calls) | ~3 min |
| Text Embedding Encoding | ~12GB RAM (CPU) | ~2 min |
| LoRA Training (Phase 1 only) | ~5-6GB VRAM | ~8 min |
| Video Sampling — Baseline B (81 frames, 50 steps) | ~7-8GB VRAM (cpu_offload) | ~28 min |
| Video Sampling — B + Pruning (default) | ~5-6GB VRAM | ~14 min (target) |
| Video Sampling — B + Pruning + Propagation | ~5-6GB VRAM | ~12 min (target) |
| **Total per case (active pipeline, Baseline B)** | — | **~33 min** |
| **Total per case (Phase 2, with pruning)** | — | **~17 min (target)** |

Note: Phase 1 full batch (4 conditions × 5 cases) took ~10.5 hours GPU time.
Phase 2 evaluation (3-4 pruning configs × 5 cases) estimated at ~6 hours.
