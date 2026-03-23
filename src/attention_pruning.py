"""Phase 2 M2.2 + M2.3: CoT-Guided Token Pruning for Wan DiT.

Implements semantic token pruning in WanTransformer3DModel's self-attention
layers using LLM-generated spatial importance maps. Cross-attention is
completely excluded from pruning.

Architecture:
  - PruningEngine: manages importance maps, timestep schedule, hooks, and caches
  - M2.2 (Spatial Pruning): merge/drop static tokens in self-attention via mean-pooling
  - M2.3 (Sparse Keyframe Propagation): cache attention output at keyframe frames,
    reuse for static tokens at intermediate frames (SparkVSR-inspired)
  - install_pruning_hooks / remove_pruning_hooks: public API

Usage:
    from src.attention_pruning import install_pruning_hooks, remove_pruning_hooks

    engine = install_pruning_hooks(
        transformer=pipe.transformer,
        importance_maps=maps,       # list[SpatialImportanceMap] or torch.Tensor
        num_frames=5,               # latent frames (after VAE temporal compression)
        tokens_h=30, tokens_w=52,   # spatial token grid (after patch embedding)
        schedule="default",         # conservative | default | aggressive
        enable_spatial_pruning=True, # M2.2: token merging
        enable_keyframe_prop=True,   # M2.3: sparse keyframe propagation
        keyframe_indices=[0, 2, 4],  # M2.3: which latent frames are keyframes
    )

    # Before each denoising step:
    engine.set_timestep(t)

    # After generation:
    remove_pruning_hooks(engine)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ── Pruning Schedule ──────────────────────────────────────────────

SCHEDULES = {
    "conservative": {
        # Only prune in the very last phase
        "thresholds": [(0.7, 0.0), (0.3, 0.0), (0.0, 0.4)],
    },
    "default": {
        # No pruning at high noise, moderate mid, aggressive late
        "thresholds": [(0.7, 0.0), (0.3, 0.4), (0.0, 0.7)],
    },
    "aggressive": {
        # Start pruning earlier, higher ratios
        "thresholds": [(0.8, 0.0), (0.4, 0.5), (0.0, 0.8)],
    },
}


def get_prune_ratio(t: float, schedule: str = "default") -> float:
    """Return the fraction of static tokens to prune at timestep t.

    Args:
        t: Current timestep value (1.0 = pure noise, 0.0 = clean).
        schedule: One of 'conservative', 'default', 'aggressive'.

    Returns:
        Float in [0, 1] — fraction of static tokens to merge/drop.
    """
    thresholds = SCHEDULES.get(schedule, SCHEDULES["default"])["thresholds"]
    for threshold, ratio in thresholds:
        if t > threshold:
            return ratio
    return thresholds[-1][1]


# ── Importance Map Processing ─────────────────────────────────────


def build_token_mask(
    importance_maps: list,
    num_frames: int,
    tokens_h: int,
    tokens_w: int,
) -> torch.Tensor:
    """Convert 8×14 importance maps to per-token binary mask.

    Interpolates keyframe importance maps across frames and upsamples
    from the coarse 8×14 grid to the actual token grid (tokens_h × tokens_w).

    Args:
        importance_maps: List of SpatialImportanceMap objects or dicts with 'grid' key.
        num_frames: Number of latent frames (e.g., 21 for 81 video frames).
        tokens_h: Spatial token grid height (e.g., 30 for 480px).
        tokens_w: Spatial token grid width (e.g., 52 for 832px).

    Returns:
        Boolean tensor of shape (num_frames, tokens_h, tokens_w).
        True = dynamic (keep), False = static (candidate for pruning).
    """
    # Extract grids from importance maps
    grids = []
    for m in importance_maps:
        if hasattr(m, "grid"):
            g = torch.tensor(m.grid, dtype=torch.float32)
        elif isinstance(m, dict):
            g = torch.tensor(m["grid"], dtype=torch.float32)
        else:
            raise ValueError(f"Unknown importance map type: {type(m)}")
        grids.append(g)  # Each is (8, 14)

    num_keyframes = len(grids)

    if num_keyframes == 0:
        # No maps — mark everything as dynamic (no pruning)
        return torch.ones(num_frames, tokens_h, tokens_w, dtype=torch.bool)

    # Stack keyframe grids: (K, 8, 14)
    kf_grids = torch.stack(grids)

    # Distribute keyframes evenly across frames and interpolate
    if num_keyframes == 1:
        # Single keyframe — broadcast to all frames
        frame_grids = kf_grids[0:1].expand(num_frames, -1, -1)
    else:
        # Linear interpolation between keyframes
        kf_indices = torch.linspace(0, num_frames - 1, num_keyframes)
        frame_grids = torch.zeros(num_frames, 8, 14)
        for f in range(num_frames):
            # Find surrounding keyframes
            t_pos = float(f)
            # Clamp to range
            if t_pos <= kf_indices[0]:
                frame_grids[f] = kf_grids[0]
            elif t_pos >= kf_indices[-1]:
                frame_grids[f] = kf_grids[-1]
            else:
                # Find the two surrounding keyframes
                for k in range(num_keyframes - 1):
                    if kf_indices[k] <= t_pos <= kf_indices[k + 1]:
                        alpha = (t_pos - kf_indices[k]) / (kf_indices[k + 1] - kf_indices[k])
                        frame_grids[f] = (1 - alpha) * kf_grids[k] + alpha * kf_grids[k + 1]
                        break

    # Upsample from (num_frames, 8, 14) to (num_frames, tokens_h, tokens_w)
    # Use nearest-neighbor to preserve sharp boundaries
    frame_grids_4d = frame_grids.unsqueeze(1)  # (F, 1, 8, 14)
    upsampled = F.interpolate(
        frame_grids_4d,
        size=(tokens_h, tokens_w),
        mode="nearest",
    ).squeeze(1)  # (F, tokens_h, tokens_w)

    # Threshold at 0.5 — any cell with >0.5 dynamic contribution is dynamic
    dynamic_mask = upsampled > 0.5

    return dynamic_mask


# ── Static Token Merging ──────────────────────────────────────────


def merge_static_tokens(
    hidden_states: torch.Tensor,
    dynamic_mask: torch.Tensor,
    prune_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Merge static tokens via vectorized mean-pooling to reduce sequence length.

    Uses a group-assignment tensor + scatter_mean for O(1) Python ops
    (no per-chunk loops). Groups static tokens into fixed-size blocks and
    computes their mean representatives using vectorized operations.

    Args:
        hidden_states: (batch, seq_len, dim) — input to self-attention.
        dynamic_mask: (num_frames, tokens_h, tokens_w) — True=dynamic.
        prune_ratio: Fraction of static tokens to merge (0=none, 1=all).

    Returns:
        pruned_states: (batch, pruned_len, dim)
        gather_indices: None (unused, kept for API compat).
        meta: Dict with bookkeeping info for scatter-back.
    """
    batch, seq_len, dim = hidden_states.shape
    num_frames = dynamic_mask.shape[0]

    # Flatten to full sequence mask: (seq_len,)
    full_mask = dynamic_mask.reshape(-1)  # True=dynamic

    # Handle sequence length mismatches
    if full_mask.shape[0] != seq_len:
        if full_mask.shape[0] < seq_len:
            full_mask = F.pad(full_mask, (0, seq_len - full_mask.shape[0]), value=True)
        else:
            full_mask = full_mask[:seq_len]

    full_mask = full_mask.to(hidden_states.device)

    num_dynamic = full_mask.sum().item()
    num_static = seq_len - num_dynamic

    if num_static == 0 or prune_ratio == 0:
        return hidden_states, None, {"pruned": False}

    # Number of representative tokens for static regions
    num_static_reps = max(1, int(num_static * (1 - prune_ratio)))

    # ── Vectorized grouping via integer division ──
    # Static token indices (sorted by position for spatial locality)
    static_indices = (~full_mask).nonzero(as_tuple=True)[0]
    dynamic_indices = full_mask.nonzero(as_tuple=True)[0]

    # Assign each static token to a group: group_id = i * num_reps // num_static
    # This evenly distributes static tokens across groups
    group_ids = torch.arange(num_static, device=hidden_states.device) * num_static_reps // num_static
    # Clamp to valid range
    group_ids = group_ids.clamp(max=num_static_reps - 1)

    # Compute group means using scatter (vectorized, no Python loops)
    static_states = hidden_states[:, static_indices, :]  # (batch, num_static, dim)
    group_ids_expanded = group_ids.unsqueeze(0).unsqueeze(-1).expand(batch, -1, dim)

    # Sum per group
    group_sums = torch.zeros(batch, num_static_reps, dim,
                             device=hidden_states.device, dtype=hidden_states.dtype)
    group_sums.scatter_add_(1, group_ids_expanded, static_states)

    # Count per group (for mean)
    group_counts = torch.zeros(num_static_reps, device=hidden_states.device)
    group_counts.scatter_add_(0, group_ids, torch.ones_like(group_ids, dtype=group_counts.dtype))
    group_counts = group_counts.clamp(min=1)  # Avoid division by zero

    # Mean = sum / count, cast back to original dtype
    static_rep_states = (group_sums / group_counts.unsqueeze(0).unsqueeze(-1)).to(hidden_states.dtype)

    # Build pruned sequence: [dynamic tokens] + [static representatives]
    dynamic_states = hidden_states[:, dynamic_indices, :]  # (batch, num_dynamic, dim)
    pruned_states = torch.cat([dynamic_states, static_rep_states], dim=1)

    meta = {
        "pruned": True,
        "batch": batch,
        "seq_len": seq_len,
        "dim": dim,
        "num_dynamic": num_dynamic,
        "num_static_reps": num_static_reps,
        "dynamic_indices": dynamic_indices,
        "static_indices": static_indices,
        "group_ids": group_ids,
        "full_mask": full_mask,
    }

    return pruned_states, None, meta


def scatter_back(
    pruned_output: torch.Tensor,
    meta: dict,
    device: torch.device,
) -> torch.Tensor:
    """Scatter pruned attention output back to full sequence length.

    Dynamic tokens placed at original positions. Static representatives
    broadcast to all tokens in their group via vectorized gather.

    Args:
        pruned_output: (batch, pruned_len, dim) — output from self-attention.
        meta: Bookkeeping dict from merge_static_tokens.
        device: Target device.

    Returns:
        full_output: (batch, seq_len, dim)
    """
    if not meta.get("pruned", False):
        return pruned_output

    batch = meta["batch"]
    seq_len = meta["seq_len"]
    dim = meta["dim"]
    num_dynamic = meta["num_dynamic"]
    dynamic_indices = meta["dynamic_indices"]
    static_indices = meta["static_indices"]
    group_ids = meta["group_ids"]

    full_output = torch.zeros(batch, seq_len, dim, device=device, dtype=pruned_output.dtype)

    # Place dynamic tokens back at original positions
    full_output[:, dynamic_indices, :] = pruned_output[:, :num_dynamic, :]

    # Broadcast static representatives back using vectorized gather
    # pruned_output[:, num_dynamic:, :] has shape (batch, num_static_reps, dim)
    # group_ids maps each static token to its representative
    static_reps = pruned_output[:, num_dynamic:, :]  # (batch, num_reps, dim)
    gather_idx = group_ids.unsqueeze(0).unsqueeze(-1).expand(batch, -1, dim)
    static_output = torch.gather(static_reps, 1, gather_idx)  # (batch, num_static, dim)
    full_output[:, static_indices, :] = static_output

    return full_output


# ── RoPE Handling ─────────────────────────────────────────────────


def prune_rotary_emb(
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    meta: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prune rotary embeddings to match pruned sequence.

    RoPE tensors have shape (1, seq_len, 1, head_dim). We need to
    gather the same indices as the pruned hidden_states.

    Uses vectorized operations: for each static group, picks the position
    of the first token in the group as the representative RoPE.
    """
    if not meta.get("pruned", False) or rotary_emb is None:
        return rotary_emb

    freqs_cos, freqs_sin = rotary_emb
    dynamic_indices = meta["dynamic_indices"]
    static_indices = meta["static_indices"]
    group_ids = meta["group_ids"]
    num_static_reps = meta["num_static_reps"]

    # Dynamic tokens: keep original positional embeddings
    dynamic_cos = freqs_cos[:, dynamic_indices, :, :]
    dynamic_sin = freqs_sin[:, dynamic_indices, :, :]

    # Static representatives: use position of first token in each group
    # Find first occurrence of each group_id (vectorized)
    # group_ids is sorted, so first occurrence is where value changes
    if num_static_reps > 0 and static_indices.shape[0] > 0:
        # For each group, the first token is at the first index where group_id == g
        # Since group_ids is monotonically non-decreasing, we can use diff
        first_in_group = torch.zeros(num_static_reps, dtype=torch.long,
                                     device=static_indices.device)
        first_in_group[0] = static_indices[0]
        if num_static_reps > 1:
            changes = (group_ids[1:] != group_ids[:-1]).nonzero(as_tuple=True)[0] + 1
            if changes.shape[0] > 0:
                first_in_group[1:1 + changes.shape[0]] = static_indices[changes]

        static_cos = freqs_cos[:, first_in_group, :, :]
        static_sin = freqs_sin[:, first_in_group, :, :]
        pruned_cos = torch.cat([dynamic_cos, static_cos], dim=1)
        pruned_sin = torch.cat([dynamic_sin, static_sin], dim=1)
    else:
        pruned_cos = dynamic_cos
        pruned_sin = dynamic_sin

    return (pruned_cos, pruned_sin)


# ── KV Cache for Temporal Sharing ─────────────────────────────────


class TemporalKVCache:
    """Caches Key/Value tensors for static tokens across denoising steps.

    LongLive-inspired: static regions don't change much between adjacent
    denoising steps, so we can reuse their KV from the previous step.

    Usage:
        cache = TemporalKVCache(num_blocks=40)
        # At each step:
        cache.step()  # Advance step counter
        # In each block's hook:
        cached_kv = cache.get(block_idx)
        cache.store(block_idx, k_static, v_static)
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._step_count = 0
        self._enabled = True

    def step(self):
        """Called at the start of each denoising step."""
        self._step_count += 1

    def has_cache(self, block_idx: int) -> bool:
        """Check if we have cached KV for this block from a previous step."""
        return block_idx in self._cache and self._step_count > 1

    def get(self, block_idx: int) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Retrieve cached (K, V) for static tokens at this block."""
        if self.has_cache(block_idx):
            return self._cache[block_idx]
        return None

    def store(self, block_idx: int, k_static: torch.Tensor, v_static: torch.Tensor):
        """Store (K, V) for static tokens at this block."""
        self._cache[block_idx] = (k_static.detach(), v_static.detach())

    def clear(self):
        """Clear all cached tensors."""
        self._cache.clear()
        self._step_count = 0


# ── M2.3: Keyframe Propagation Cache ─────────────────────────────


class KeyframeOutputCache:
    """Caches self-attention OUTPUT for static tokens at keyframe frames.

    SparkVSR-inspired: static regions don't change between keyframes, so their
    attention output at a keyframe frame is reusable for intermediate frames.

    Within a single denoising step, the token sequence is F*H*W flattened.
    At keyframe frame positions: compute attention normally, cache output for
    static tokens. At intermediate frames: skip attention for static tokens,
    reuse cached output from the nearest preceding keyframe.

    Usage:
        cache = KeyframeOutputCache(
            num_blocks=40,
            keyframe_indices=[0, 2, 4],  # latent frame indices
            num_frames=5,
            tokens_per_frame=1560,       # H*W tokens per frame
        )
        # Before each denoising step:
        cache.new_step()
        # In each block's post-hook:
        output = cache.process(block_idx, frame_idx, output, is_static_mask)
    """

    def __init__(
        self,
        num_blocks: int,
        keyframe_indices: list[int],
        num_frames: int,
        tokens_per_frame: int,
    ):
        self.num_blocks = num_blocks
        self.keyframe_set = set(keyframe_indices)
        self.keyframe_indices = sorted(keyframe_indices)
        self.num_frames = num_frames
        self.tokens_per_frame = tokens_per_frame
        # Per-block cache: block_idx -> {frame_idx: (static_output,)}
        self._cache: dict[int, dict[int, torch.Tensor]] = {}
        self.stats = {"frames_propagated": 0, "frames_computed": 0}

    def new_step(self):
        """Reset cache at the start of each denoising step."""
        self._cache.clear()

    def is_keyframe(self, frame_idx: int) -> bool:
        """Check if this latent frame is a keyframe."""
        return frame_idx in self.keyframe_set

    def nearest_keyframe(self, frame_idx: int) -> int:
        """Find the nearest preceding keyframe for an intermediate frame."""
        best = self.keyframe_indices[0]
        for kf in self.keyframe_indices:
            if kf <= frame_idx:
                best = kf
            else:
                break
        return best

    def store(self, block_idx: int, frame_idx: int, static_output: torch.Tensor):
        """Cache attention output for static tokens at a keyframe frame."""
        if block_idx not in self._cache:
            self._cache[block_idx] = {}
        self._cache[block_idx][frame_idx] = static_output.detach()

    def get(self, block_idx: int, frame_idx: int) -> Optional[torch.Tensor]:
        """Retrieve cached static output from nearest preceding keyframe."""
        src_frame = self.nearest_keyframe(frame_idx)
        if block_idx in self._cache and src_frame in self._cache[block_idx]:
            return self._cache[block_idx][src_frame]
        return None


# ── Pruning Engine ────────────────────────────────────────────────


class PruningEngine:
    """Central controller for CoT-guided token pruning.

    Manages the importance map, pruning schedule, hooks, and KV cache.
    Install on a WanTransformer3DModel, then call set_timestep() before
    each denoising step.
    """

    def __init__(
        self,
        importance_maps: list,
        num_frames: int,
        tokens_h: int,
        tokens_w: int,
        schedule: str = "default",
        temporal_sharing: bool = False,
        num_blocks: int = 40,
        enable_spatial_pruning: bool = True,
        enable_keyframe_prop: bool = False,
        keyframe_indices: Optional[list[int]] = None,
    ):
        self.schedule = schedule
        self.temporal_sharing = temporal_sharing
        self.enable_spatial_pruning = enable_spatial_pruning
        self.enable_keyframe_prop = enable_keyframe_prop
        self.current_timestep: float = 1.0
        self.current_prune_ratio: float = 0.0
        self._hooks: list = []
        self._current_meta: dict = {}  # Per-block meta for scatter-back
        self.num_frames = num_frames
        self.tokens_h = tokens_h
        self.tokens_w = tokens_w
        self.tokens_per_frame = tokens_h * tokens_w

        # Build token-level dynamic mask from importance maps
        self.dynamic_mask = build_token_mask(
            importance_maps, num_frames, tokens_h, tokens_w,
        )

        # KV cache for temporal sharing (LongLive-style step-level)
        self.kv_cache = TemporalKVCache(num_blocks) if temporal_sharing else None

        # M2.3: Keyframe Propagation Cache (SparkVSR-style frame-level)
        self.keyframe_cache = None
        if enable_keyframe_prop and keyframe_indices is not None:
            self.keyframe_cache = KeyframeOutputCache(
                num_blocks=num_blocks,
                keyframe_indices=keyframe_indices,
                num_frames=num_frames,
                tokens_per_frame=self.tokens_per_frame,
            )

        # Statistics
        self.stats = {
            "steps_pruned": 0,
            "steps_total": 0,
            "tokens_saved_total": 0,
            "keyframe_frames_computed": 0,
            "keyframe_frames_propagated": 0,
        }

    def set_timestep(self, t: float):
        """Update the current denoising timestep. Call before each step."""
        self.current_timestep = t
        self.current_prune_ratio = get_prune_ratio(t, self.schedule)
        self.stats["steps_total"] += 1
        if self.current_prune_ratio > 0:
            self.stats["steps_pruned"] += 1
        if self.kv_cache is not None:
            self.kv_cache.step()
        if self.keyframe_cache is not None:
            self.keyframe_cache.new_step()
        # Clear per-block meta at each step
        self._current_meta.clear()

    def install(self, transformer: nn.Module):
        """Register forward hooks on all self-attention blocks.

        Hooks are ONLY placed on attn1 (self-attention).
        attn2 (cross-attention) is left completely untouched.

        Also installs a transformer-level pre-hook that auto-detects
        the current denoising timestep from forward() args, so callers
        don't need to manually call set_timestep() or use callbacks.
        """
        # Transformer-level hook: auto-extract timestep before any block runs
        transformer_pre = transformer.register_forward_pre_hook(
            self._make_timestep_hook(transformer),
            with_kwargs=True,
        )
        self._hooks.append(transformer_pre)

        for block_idx, block in enumerate(transformer.blocks):
            # Pre-hook: prune tokens before self-attention
            pre_hook = block.attn1.register_forward_pre_hook(
                self._make_pre_hook(block_idx),
                with_kwargs=True,
            )
            self._hooks.append(pre_hook)

            # Post-hook: scatter output back after self-attention
            post_hook = block.attn1.register_forward_hook(
                self._make_post_hook(block_idx),
            )
            self._hooks.append(post_hook)

    def remove(self):
        """Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self.kv_cache is not None:
            self.kv_cache.clear()
        if self.keyframe_cache is not None:
            self.keyframe_cache._cache.clear()

    def _make_pre_hook(self, block_idx: int):
        """Create a forward_pre_hook for attn1 at block_idx.

        Supports both M2.2 (spatial pruning) and M2.3 (keyframe propagation).
        M2.2 merges static tokens to reduce sequence length.
        M2.3 is handled in the post-hook (cache/restore output per frame).
        """
        engine = self

        def hook(module, args, kwargs):
            # Determine if M2.2 spatial pruning is active this step
            do_spatial = (
                engine.enable_spatial_pruning
                and engine.current_prune_ratio > 0
            )

            if not do_spatial:
                engine._current_meta[block_idx] = {"pruned": False}
                return args, kwargs

            hidden_states = args[0] if args else kwargs.get("hidden_states")
            if hidden_states is None:
                engine._current_meta[block_idx] = {"pruned": False}
                return args, kwargs

            # Merge static tokens
            pruned_states, _, meta = merge_static_tokens(
                hidden_states,
                engine.dynamic_mask.to(hidden_states.device),
                engine.current_prune_ratio,
            )

            if not meta.get("pruned", False):
                engine._current_meta[block_idx] = {"pruned": False}
                return args, kwargs

            # Track stats
            tokens_saved = hidden_states.shape[1] - pruned_states.shape[1]
            engine.stats["tokens_saved_total"] += tokens_saved

            # Store meta for the post-hook to use
            engine._current_meta[block_idx] = meta

            # Wan attn1 call: attn1(hidden_states, encoder_hidden_states, attention_mask, rotary_emb)
            # rotary_emb is typically args[3] (positional), not a kwarg.
            # We must prune both hidden_states AND rotary_emb to match.
            args_list = list(args)
            args_list[0] = pruned_states

            # Check for rotary_emb in positional args (index 3) or kwargs
            rotary_emb = None
            rotary_in_args = False
            if len(args_list) > 3 and args_list[3] is not None:
                rotary_emb = args_list[3]
                rotary_in_args = True
            elif "rotary_emb" in kwargs and kwargs["rotary_emb"] is not None:
                rotary_emb = kwargs["rotary_emb"]

            if rotary_emb is not None:
                pruned_rotary = prune_rotary_emb(rotary_emb, meta)
                if rotary_in_args:
                    args_list[3] = pruned_rotary
                else:
                    kwargs = dict(kwargs)
                    kwargs["rotary_emb"] = pruned_rotary

            return tuple(args_list), kwargs

        return hook

    def _make_post_hook(self, block_idx: int):
        """Create a forward_hook for attn1 at block_idx.

        Handles both M2.2 scatter-back and M2.3 keyframe propagation.

        M2.2: Scatters pruned output back to full sequence length.
        M2.3: At keyframe frames, caches output for static tokens.
              At intermediate frames, replaces static token output with
              cached values from nearest preceding keyframe.
        """
        engine = self

        def hook(module, input, output):
            meta = engine._current_meta.get(block_idx, {})

            # Step 1: M2.2 scatter-back (if spatial pruning was active)
            if meta.get("pruned", False):
                output = scatter_back(output, meta, output.device)

            # Step 2: M2.3 keyframe propagation
            # Only propagate during high-noise steps (t > 0.3) — macro structure phase.
            # At t < 0.3 (texture refinement), every frame recomputes fresh attention
            # to avoid visible temporal freeze/stutter in fine details.
            if (engine.keyframe_cache is not None
                    and engine.current_prune_ratio > 0
                    and engine.current_timestep > 0.3):
                output = engine._apply_keyframe_propagation(block_idx, output)

            return output

        return hook

    def _apply_keyframe_propagation(
        self, block_idx: int, output: torch.Tensor
    ) -> torch.Tensor:
        """M2.3: Cache/restore static token output at frame level.

        At keyframe frames: cache ALL token output for that frame slice.
        At intermediate frames: replace static token positions with cached
        values from the nearest keyframe, using position-indexed lookup
        (handles varying static token counts between frames).

        Args:
            block_idx: Which transformer block.
            output: (batch, seq_len, dim) — full attention output.

        Returns:
            Modified output with static tokens propagated at intermediate frames.
        """
        cache = self.keyframe_cache
        batch, seq_len, dim = output.shape
        tpf = self.tokens_per_frame  # tokens per frame
        device = output.device

        # Flatten spatial mask per frame: (num_frames, tokens_per_frame)
        flat_mask = self.dynamic_mask.reshape(self.num_frames, -1).to(device)

        # Ensure we don't exceed sequence length
        expected_len = self.num_frames * tpf
        if seq_len != expected_len:
            # Sequence length mismatch — skip propagation
            return output

        for f in range(self.num_frames):
            start = f * tpf
            end = start + tpf

            if cache.is_keyframe(f):
                # Cache the FULL frame slice (all tokens, both dynamic and static)
                frame_output = output[:, start:end, :].clone()
                cache.store(block_idx, f, frame_output)
                self.stats["keyframe_frames_computed"] += 1
            else:
                # Intermediate frame: get cached full-frame output from nearest keyframe
                cached_frame = cache.get(block_idx, f)
                if cached_frame is None:
                    continue

                # Current frame's static mask
                frame_static_mask = ~flat_mask[f]  # True = static
                if frame_static_mask.sum() == 0:
                    continue

                # Nearest keyframe's static mask
                src_kf = cache.nearest_keyframe(f)
                kf_static_mask = ~flat_mask[src_kf]  # True = static

                # Only propagate positions that are static in BOTH frames
                # This handles varying importance maps across frames safely
                shared_static = frame_static_mask & kf_static_mask
                if shared_static.sum() == 0:
                    continue

                static_positions = shared_static.nonzero(as_tuple=True)[0]

                # Replace static token output with cached keyframe values
                # cached_frame is (batch, tpf, dim), indexed by local position
                output[:, start + static_positions, :] = cached_frame[
                    :, static_positions, :
                ].to(device=device, dtype=output.dtype)
                self.stats["keyframe_frames_propagated"] += 1

        return output

    def _make_timestep_hook(self, transformer: nn.Module):
        """Create a forward_pre_hook for the transformer to auto-detect timestep.

        Extracts timestep from the forward() call args and normalizes it
        to [0, 1] range (1=pure noise, 0=clean). This fires BEFORE any
        block's attn1 hooks, so the engine always has the correct timestep.
        """
        engine = self

        def hook(module, args, kwargs):
            # WanTransformer3DModel.forward(hidden_states, timestep, encoder_hidden_states, ...)
            # timestep is arg[1] or kwargs["timestep"]
            if len(args) >= 2:
                timestep = args[1]
            else:
                timestep = kwargs.get("timestep")

            if timestep is None:
                return

            # Normalize to [0, 1]
            # Flow-matching schedulers: timesteps may be in [0, num_train_timesteps]
            # or already in [0, 1]. The timestep could be a per-token tensor (Wan 2.2)
            # or a batch tensor.
            if isinstance(timestep, torch.Tensor):
                t_val = timestep.float().mean().item()
            else:
                t_val = float(timestep)

            # If > 1, assume range [0, 1000] and normalize
            if t_val > 1.0:
                t_val = t_val / 1000.0

            engine.set_timestep(t_val)

        return hook

    def get_stats(self) -> dict:
        """Return pruning statistics."""
        stats = dict(self.stats)
        if stats["steps_total"] > 0:
            stats["prune_rate"] = stats["steps_pruned"] / stats["steps_total"]
        dynamic_count = self.dynamic_mask.sum().item()
        total_count = self.dynamic_mask.numel()
        stats["dynamic_pct"] = round(100 * dynamic_count / total_count, 1)
        stats["static_pct"] = round(100 * (1 - dynamic_count / total_count), 1)
        stats["m22_spatial_pruning"] = self.enable_spatial_pruning
        stats["m23_keyframe_prop"] = self.enable_keyframe_prop
        return stats


# ── Public API ────────────────────────────────────────────────────


def install_pruning_hooks(
    transformer: nn.Module,
    importance_maps: list,
    num_frames: int = 21,
    tokens_h: int = 30,
    tokens_w: int = 52,
    schedule: str = "default",
    temporal_sharing: bool = False,
    enable_spatial_pruning: bool = True,
    enable_keyframe_prop: bool = False,
    keyframe_indices: Optional[list[int]] = None,
) -> PruningEngine:
    """Install CoT-guided token pruning hooks on a WanTransformer3DModel.

    This is the main entry point for Phase 2 pruning. Call this after
    loading the pipeline but before running inference.

    Args:
        transformer: The WanTransformer3DModel instance (pipe.transformer).
        importance_maps: List of SpatialImportanceMap objects or dicts.
        num_frames: Number of latent frames (after VAE temporal compression).
            For 81 video frames with temporal_factor=4: (81-1)//4+1 = 21.
        tokens_h: Spatial token grid height after patch embedding.
            For 480px with VAE(8) and patch(2): 480/8/2 = 30.
        tokens_w: Spatial token grid width after patch embedding.
            For 832px with VAE(8) and patch(2): 832/8/2 = 52.
        schedule: Pruning aggressiveness — 'conservative', 'default', 'aggressive'.
        temporal_sharing: Enable KV cache reuse for static tokens across steps.
        enable_spatial_pruning: M2.2 — merge/drop static tokens in self-attn.
        enable_keyframe_prop: M2.3 — cache/reuse output at keyframe frames.
        keyframe_indices: M2.3 — which latent frame indices are keyframes.

    Returns:
        PruningEngine instance. Call engine.set_timestep(t) before each
        denoising step, and remove_pruning_hooks(engine) when done.

    Example:
        engine = install_pruning_hooks(pipe.transformer, maps,
                                       enable_spatial_pruning=True,
                                       enable_keyframe_prop=True,
                                       keyframe_indices=[0, 10, 20])
        for t in scheduler.timesteps:
            engine.set_timestep(t)
            output = pipe.transformer(...)
        remove_pruning_hooks(engine)
    """
    num_blocks = len(list(transformer.blocks))

    engine = PruningEngine(
        importance_maps=importance_maps,
        num_frames=num_frames,
        tokens_h=tokens_h,
        tokens_w=tokens_w,
        schedule=schedule,
        temporal_sharing=temporal_sharing,
        num_blocks=num_blocks,
        enable_spatial_pruning=enable_spatial_pruning,
        enable_keyframe_prop=enable_keyframe_prop,
        keyframe_indices=keyframe_indices,
    )

    engine.install(transformer)
    return engine


def remove_pruning_hooks(engine: PruningEngine):
    """Remove all pruning hooks and free resources.

    Args:
        engine: The PruningEngine returned by install_pruning_hooks.
    """
    stats = engine.get_stats()
    engine.remove()
    return stats


def compute_token_dimensions(config: dict, num_frames: int = 81) -> dict:
    """Compute token grid dimensions from config for convenience.

    Args:
        config: The loaded config.yaml dict.
        num_frames: Number of video frames to generate.

    Returns:
        Dict with num_latent_frames, tokens_h, tokens_w.
    """
    h = config["video"]["height"]
    w = config["video"]["width"]
    vae_temporal_factor = 4
    vae_spatial_factor = 8
    patch_spatial = 2  # Wan2.1 patch size (spatial)

    num_latent_frames = (num_frames - 1) // vae_temporal_factor + 1
    tokens_h = h // vae_spatial_factor // patch_spatial
    tokens_w = w // vae_spatial_factor // patch_spatial

    return {
        "num_latent_frames": num_latent_frames,
        "tokens_h": tokens_h,
        "tokens_w": tokens_w,
        "total_tokens": num_latent_frames * tokens_h * tokens_w,
    }
