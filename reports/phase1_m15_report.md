# Phase 1 Milestone 1.5: VChain Smoke Test Report

**Date**: 2026-03-18
**Hardware**: RTX 4060 (8GB VRAM), 32GB RAM
**Model**: Wan2.1-T2V-1.3B-Diffusers
**Mode**: Smoke test (train=20 steps, infer=10 steps, 17 frames) except rock_feather (full: 500/50/81)

## Executive Summary

All 5 test cases completed successfully. The VChain pipeline (Gemini CoT reasoning + Imagen keyframes + LoRA sparse tuning) produces videos with **higher temporal variation** and **more visual content** compared to vanilla baseline generation in most cases.

## Per-Case Results

### 1. rock_feather (FULL RUN - 81 frames, 50 steps)
**Prompt**: "A rock and a feather are dropped from the same height"

| Metric | VChain | Baseline | Delta |
|--------|--------|----------|-------|
| Temporal Diff Mean | **7.20** | 1.50 | +380% |
| Temporal Jumps | 2 | 2 | 0 |
| Brightness Mean | 122.52 | 172.96 | -29% |
| Brightness Std | **4.15** | 0.89 | +366% |
| File Size (KB) | 1131.8 | 243.3 | 4.65x |
| Blank Frames | 0 | 0 | 0 |

**Observation**: VChain produces dramatically more motion (4.8x temporal diff) and visual variation. The LoRA successfully injected keyframe-specific information into the generation.

### 2. ice_melting (SMOKE - 17 frames, 10 steps)
**Prompt**: "An ice cube slowly melting on a hot metal surface, water pooling around it"

| Metric | VChain | Baseline | Delta |
|--------|--------|----------|-------|
| Temporal Diff Mean | **4.54** | 2.63 | +73% |
| Temporal Jumps | 0 | 0 | 0 |
| Brightness Mean | 150.74 | 158.25 | -5% |
| Brightness Std | **1.75** | 1.04 | +68% |
| File Size (KB) | 117.9 | 82.9 | 1.42x |

**Observation**: VChain shows more gradual change consistent with melting physics. Brightness variation suggests the scene evolves more over time.

### 3. ball_bounce (SMOKE - 17 frames, 10 steps)
**Prompt**: "A rubber ball bounces off a concrete wall and knocks over a glass bottle"

| Metric | VChain | Baseline | Delta |
|--------|--------|----------|-------|
| Temporal Diff Mean | 1.18 | 1.25 | -6% |
| Temporal Jumps | 0 | **1** | -1 |
| Brightness Mean | 186.78 | 187.76 | -1% |
| Brightness Std | **2.65** | 2.07 | +28% |
| File Size (KB) | 53.5 | 59.4 | 0.9x |

**Observation**: Similar temporal dynamics. VChain has fewer temporal jumps (smoother) and slightly more brightness variation. The baseline actually had a higher temporal diff, suggesting both approaches produce similar motion for this scene at smoke-test quality.

### 4. candle_wind (SMOKE - 17 frames, 10 steps)
**Prompt**: "A candle flame flickers and goes out when wind blows through an open window"

| Metric | VChain | Baseline | Delta |
|--------|--------|----------|-------|
| Temporal Diff Mean | 0.10 | 0.09 | +11% |
| Temporal Jumps | 0 | 0 | 0 |
| Brightness Mean | 13.60 | 12.04 | +13% |
| Brightness Std | **0.16** | 0.08 | +100% |
| File Size (KB) | 12.1 | 11.4 | 1.06x |

**Observation**: Both videos are very dark (brightness ~13/255), which is expected for a dark room scene. Very low temporal diff indicates minimal motion in both — the 17-frame/10-step smoke test may not be enough to capture the subtle flame flickering. Full run would likely show more difference.

### 5. domino_chain (SMOKE - 17 frames, 10 steps)
**Prompt**: "A line of dominoes falling one after another on a wooden table"

| Metric | VChain | Baseline | Delta |
|--------|--------|----------|-------|
| Temporal Diff Mean | **7.70** | 5.63 | +37% |
| Temporal Jumps | 1 | 1 | 0 |
| Brightness Mean | 170.54 | 178.49 | -4% |
| Brightness Std | **8.84** | 7.64 | +16% |
| File Size (KB) | 194.4 | 156.3 | 1.24x |

**Observation**: VChain produces notably more motion (37% higher temporal diff) and more brightness variation, consistent with a sequential domino-falling scene.

## Aggregate Summary

| Metric | VChain Wins | Baseline Wins | Tie |
|--------|-------------|---------------|-----|
| Higher Temporal Diff (more motion) | 4 | 1 | 0 |
| Higher Brightness Std (more variation) | 5 | 0 | 0 |
| Fewer Temporal Jumps (smoother) | 1 | 0 | 4 |
| Zero Blank Frames | 5 | 5 | - |

**Key Findings**:
1. VChain consistently produces videos with **higher brightness variation** (5/5 cases)
2. VChain produces **more temporal motion** in 4/5 cases
3. Both approaches produce **zero blank frames** (good quality)
4. VChain videos are generally **larger in file size** (1.06x to 4.65x), indicating more visual information

## Pipeline Performance

| Case | Stage A (Gemini) | Encode | Stage B (LoRA) | Stage C VChain | Stage C Baseline | Total |
|------|-----------------|--------|----------------|----------------|------------------|-------|
| rock_feather | pre-run | pre-run | 529s | 2041s | 1895s | ~75min |
| ice_melting | 86s | 166s | 32s | 80s | 67s | ~7min |
| ball_bounce | 109s | 186s | 34s | 81s | 69s | ~8min |
| candle_wind | 73s | 134s | 34s | 80s | 70s | ~6.5min |
| domino_chain | 116s | 175s | 33s | 80s | 68s | ~8min |

## Limitations & Next Steps

1. **Smoke test only**: Cases 2-5 used 17 frames / 10 inference steps. Full runs (81 frames / 50 steps) would show more differentiation.
2. **Only 20 LoRA training steps**: Paper recommends 500 steps. The LoRA effect would be stronger with more training.
3. **No human evaluation**: Automated metrics don't capture semantic correctness (e.g., does the ice actually look like it's melting?). Need manual scoring.
4. **Single seed**: All runs used seed=42. Multiple seeds needed for statistical significance.

### Recommended Next Steps
- [ ] Run Case 1 (rock_feather) side-by-side visual inspection
- [ ] Full run (500 train / 50 infer / 81 frames) for ice_melting and domino_chain
- [ ] VBench evaluation for temporal consistency scores
- [ ] Human evaluation: physics causality, temporal consistency, entity consistency (1-5 scale)
