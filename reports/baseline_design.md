# Stronger Baselines — Design Document

## Problem: Compute Imbalance

VChain uses: LLM reasoning + Imagen keyframes + LoRA training + LoRA-loaded inference.
Current Baseline A uses: same concat_prompt but vanilla inference (no LoRA).

Reviewers will ask: "Is the improvement from LoRA, from better text, or from the visual anchor?"

## Ablation Matrix

| Condition | Short Prompt | CoT Chain Prompt | LoRA | Image Anchor | Purpose |
|-----------|:---:|:---:|:---:|:---:|---------|
| **Baseline A** (vanilla) | X | | | | Pure vanilla T2V |
| **Baseline B** (current) | | X | | | Dense text, no LoRA — is text enough? |
| **Baseline C** (I2V-init) | | X | | X | Image anchor, no LoRA — is the image enough? |
| **VChain** (full) | | X | X | (via LoRA) | Full method |

Note: What we previously called "baseline" is actually Baseline B (dense prompting), since
`prompt_embeds.pt` already encodes the concat_prompt. We need to add Baseline A (short prompt)
and Baseline C (image-conditioned).

## Baseline A: Vanilla Short Prompt

**What**: Encode only the original user prompt (e.g., "A rock and a feather are dropped from
the same height"), generate with vanilla Wan T2V.

**Why**: Establishes the true "no CoT" baseline. Shows what vanilla model does with minimal prompt.

**Implementation**:
- Encode `chain_data["user_prompt"]` → `short_prompt_embeds.pt`
- Generate with vanilla pipeline using short_prompt_embeds

## Baseline B: Dense Prompting (already exists as current "baseline")

**What**: Use the full CoT concat_prompt with vanilla Wan T2V (no LoRA).

**Why**: Tests if the detailed causal chain text alone improves generation.

**Implementation**: Already implemented — current `baseline` mode uses `prompt_embeds.pt`
which encodes the concat_prompt.

## Baseline C: Image-Conditioned (VAE-Init)

**What**: Use the first keyframe image as a visual anchor for generation.

**Why**: VChain's LoRA implicitly learns to reproduce keyframe visual content. Testing
if simply initializing from the keyframe latent achieves similar results without LoRA.

**Approach — Latent Blending at Frame 0**:
The Wan2.1-T2V-1.3B model does NOT have `image_dim` (no CLIP cross-attention for I2V).
The official I2V models are 14B+ (impossible on 8GB VRAM).

Instead, we use **noise-blended latent initialization**:
1. Encode first keyframe through VAE → `z_img` (shape [1, 16, 1, H/8, W/8])
2. Generate pure noise `z_noise` (shape [1, 16, F, H/8, W/8])
3. At frame 0: blend `z_noise[:,:,0] = sigma * z_noise[:,:,0] + (1-sigma) * z_img`
   where sigma = initial_timestep (so frame 0 has image signal at t=0 level)
4. Run normal denoising — the model will "extend" from the initialized frame 0

This is the same principle as SDEdit / img2img: start from a partially noised image.

## Task 3: CoT-Guided Token Pruning (Phase 2 Proposal)

### Motivation
Wan2.1 DiT processes every spatial token equally in its cross-attention layers, but the LLM's
CoT output already knows *which regions matter* (entities, interactions) and *which are static
background*. We can exploit this asymmetry to accelerate inference without quality loss on
the semantically important regions.

### Conceptual Proposal (3-4 bullets)

1. **LLM-Generated Spatial Importance Maps**: During Stage A (CoT reasoning), instruct Gemini
   to output not just bounding boxes but a per-keyframe **importance mask** — a coarse grid
   (e.g., 8×14 matching the latent spatial resolution) where each cell is labeled `dynamic`
   (entities, interactions, motion), `semi-static` (slow-changing background), or `static`
   (sky, walls, unchanging regions). This adds ~50 tokens to the LLM output but provides a
   free semantic prior unavailable to the diffusion model alone.

2. **Token Pruning in DiT Cross-Attention**: At each transformer block's cross-attention layer,
   use the importance mask to **drop or merge** spatial tokens in `static` regions. Concretely:
   for spatial positions labeled `static`, replace the full self-attention computation with a
   single aggregated representative token (mean-pool within each static region). This reduces
   the effective sequence length by 30-60% for typical scenes (e.g., "ball bouncing in a room"
   — the room walls/floor are static). The key insight: static background tokens attend to
   similar text embeddings and produce near-identical attention patterns, so merging them
   preserves output quality.

3. **Timestep-Adaptive Pruning Schedule**: Pruning aggressiveness should vary with the diffusion
   timestep. Early denoising steps (high noise, t ≈ 1.0) establish global composition and
   benefit most from full attention. Late steps (low noise, t < 0.3) refine local texture
   where static regions are already settled. Proposed schedule: **no pruning for t > 0.7**
   (first ~15 steps), **moderate pruning (drop 40% static tokens) for 0.3 < t < 0.7**, and
   **aggressive pruning (drop 70% static tokens) for t < 0.3**. This preserves structural
   coherence while maximizing speedup in the refinement phase.

4. **Temporal Token Sharing Across Frames**: For video DiT specifically, `static` regions have
   nearly identical latent representations across consecutive frames. Instead of computing
   attention for all F×H×W tokens, **share the computed key/value tensors** of static spatial
   positions across temporal frames within each attention block. This is equivalent to a
   structured sparse attention pattern where static tokens attend only to the first frame's
   representation. Combined with spatial pruning, this could yield **2-3× inference speedup**
   while maintaining quality on dynamic foreground content — directly addressing the compute
   imbalance critique by making VChain's inference phase itself faster.

### Expected Impact
- **Inference speedup**: 2-3× on scenes with >50% static background (most real-world cases)
- **Quality preservation**: Dynamic regions (the parts evaluators care about) receive full attention
- **Unique contribution**: Unlike generic token pruning (ToMe, etc.), our pruning is *semantically
  guided by the LLM's causal reasoning* — the LLM knows what's important because it planned the scene
- **Integration point**: Plugs into existing VChain pipeline between Stage A and Stage C with zero
  changes to LoRA training (Stage B)
