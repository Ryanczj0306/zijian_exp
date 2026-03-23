# Domain Knowledge Base for Claude Code

This project is inspired by state-of-the-art research in video generation. When implementing the code, please refer to the methodologies extracted below:

## 1. Reference: VideoDirectorGPT (arXiv:2309.15091)
- **Core Concept**: Uses LLM for Video Content Planning.
- **What to borrow**: In our `llm_planner.py`, the LLM must generate a multi-scene "Video Plan" JSON. This plan must explicitly contain: Scene descriptions, Entities with 2D Bounding Boxes, Backgrounds, and Consistency Groupings (tracking the same object across scenes).
- **Phase 2 connection**: The bounding box concept is upgraded into **Spatial Importance Maps** (0/1 grid) for token pruning in `attention_pruning.py`.

## 2. Reference: VChain (arXiv:2510.05094)
- **Core Concept**: Inference-Time Chain-of-Visual-Thought via Sparse Tuning.
- **What we adopted**: Stage A — the LLM generates a causal chain of events with sparse keyframe images (Visual Thoughts). This feeds Baseline B's dense prompt and Phase 2's importance maps.
- **What we tested and deprecated**: Stage B — LoRA sparse tuning (rank=16, alpha=16, flow-matching loss). Phase 1 empirical results showed that on Wan2.1-T2V-1.3B with 8GB VRAM, LoRA tuning disrupts the flow-matching manifold and causes quality degradation. The primary value of VChain in our pipeline is **Stage A reasoning**, not Stage B tuning.
- **Historical code**: `scripts/run_case.py` (Stage B) — preserved as reference.

## 3. Reference for Phase 2: VideoDirectorGPT (arXiv:2309.15091) & Token Pruning
- **Core Concept**: Using LLM for Spatial Layout Planning, translated into compute efficiency.
- **What to borrow**: In Phase 2, we are upgrading the bounding box concept from VideoDirectorGPT into a **Spatial Importance Map (0/1 Grid)**. The LLM acts as a director to pre-calculate which spatial tokens are "dynamic" (1) and which are "static background" (0).
- **Implementation Note**: For `attention_pruning.py`, we use this 0/1 grid to perform **CoT-Guided Token Pruning** on the Wan DiT architecture. Tokens corresponding to '0' are mean-pooled during **Self-Attention only** (`attn1`). Cross-Attention (`attn2`) is **excluded** from pruning — its KV comes from text embeddings (not spatial tokens), so pruning the query side would destroy text conditioning on static regions. Self-attention dominates FLOPs anyway (O(N^2) on 32K+ spatial tokens vs ~256 text tokens in cross-attention).

## 4. Reference for Phase 2: LongLive (arXiv:2509.22622) & Temporal Token Sharing
- **Core Concept**: Efficient long video generation via KV-Recache and dropping redundant temporal history.
- **What to borrow**: Temporal sharing of K/V tensors for static regions across denoising steps.
- **Implementation Note**: Wan2.1 uses **unified 3D attention** (not separate temporal/spatial blocks). `TemporalKVCache` in `attention_pruning.py` implements step-level K/V reuse: for tokens marked '0' (static), cache K/V across denoising steps (t dimension) instead of recomputing.
- **Relationship to M2.3**: LongLive reuses K/V across **denoising steps** (t dimension). Our M2.3 (Sparse Keyframe Propagation) extends this to reuse K/V across **frames** (f dimension) at keyframe boundaries. These are complementary optimizations that can be stacked.

## 5. Reference: SparkVSR (arXiv:2603.16864) & Sparse Keyframe Propagation

- **Core Concept**: Interactive video enhancement guided by sparse, high-resolution keyframes. SparkVSR processes only user-selected keyframes at full resolution and propagates those features to intermediate frames, avoiding redundant computation on temporally coherent regions.

- **Connection to M2.3 (Sparse Keyframe Propagation)**: SparkVSR's key insight — that intermediate frames in static regions can reuse features computed at sparse keyframe positions — maps directly to our Phase 2 K/V cache propagation design:
  - **SparkVSR HR keyframes** = our Visual Thought keyframe frame indices (3-6 positions from Stage A)
  - **SparkVSR feature propagation** = our K/V tensor propagation in DiT self-attention
  - **SparkVSR "non-interactive regions"** = our static tokens (importance map = 0)
  - In SparkVSR, high-res features are computed only at keyframe positions and propagated to neighbors. In our M2.3, full K/V tensors are computed only at keyframe frame indices for static tokens, and reused/propagated for intermediate frames. The semantic guarantee is the same: static regions do not change between keyframes, so their K/V representations are temporally redundant and safe to reuse.

- **Connection to Phase 3 (Future)**: SparkVSR also provides a post-processing pathway to upscale our 480p Wan2.1 generations to 1080p high resolution using the original Gemini Imagen keyframes as sparse anchors.

- **Implementation Note**: The existing `TemporalKVCache` class shares K/V across denoising steps; M2.3 extends this via `KeyframeKVCache` that shares across frames within a single denoising step at keyframe boundaries.
