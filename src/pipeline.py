"""Pipeline orchestrators with timeline progress tracking.

Two pipelines:
  - run_vchain_pipeline()  → Phase 1: VChain (reasoning → LoRA tune → generate)
  - run_pipeline()         → Phase 2 legacy (storyboard → conditions → generate)
"""

import time
from pathlib import Path

import yaml

from .condition_adapter import generate_conditions, sparse_tune
from .llm_planner import plan, reason_visual_thoughts, save_storyboard
from .wan_generator import generate, generate_with_lora

ROOT = Path(__file__).resolve().parent.parent

# ── Timeline progress tracker ──────────────────────────────────────


class PipelineTracker:
    """Visual timeline tracker for multi-stage pipelines."""

    STAGE_ICONS = {
        "pending": "[ ]",
        "running": "[>>]",
        "done": "[OK]",
        "failed": "[!!]",
    }

    def __init__(self, stages: list[tuple[str, str]]):
        """stages: list of (stage_id, display_name)"""
        self.stages = stages
        self.status: dict[str, str] = {sid: "pending" for sid, _ in stages}
        self.times: dict[str, float] = {}
        self._start: dict[str, float] = {}
        self.t0 = time.time()

    def start(self, stage_id: str):
        self.status[stage_id] = "running"
        self._start[stage_id] = time.time()
        self._print_timeline()

    def done(self, stage_id: str, detail: str = ""):
        self.status[stage_id] = "done"
        self.times[stage_id] = time.time() - self._start[stage_id]
        self._print_timeline(detail)

    def fail(self, stage_id: str, error: str = ""):
        self.status[stage_id] = "failed"
        if stage_id in self._start:
            self.times[stage_id] = time.time() - self._start[stage_id]
        self._print_timeline(error)

    def _fmt_time(self, seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.0f}s"
        m, s = divmod(int(seconds), 60)
        return f"{m}m{s:02d}s"

    def _print_timeline(self, detail: str = ""):
        elapsed = time.time() - self.t0
        parts = []
        for sid, name in self.stages:
            icon = self.STAGE_ICONS[self.status[sid]]
            if self.status[sid] == "done":
                t = self._fmt_time(self.times[sid])
                parts.append(f"{icon} {name} ({t})")
            elif self.status[sid] == "running":
                running_for = self._fmt_time(time.time() - self._start[sid])
                parts.append(f"{icon} {name} ({running_for}...)")
            elif self.status[sid] == "failed":
                parts.append(f"{icon} {name}")
            else:
                parts.append(f"{icon} {name}")

        bar = " -> ".join(parts)
        print(f"\n{'=' * 70}")
        print(f"  PIPELINE  [{self._fmt_time(elapsed)}]  {bar}")
        if detail:
            print(f"  {detail}")
        print(f"{'=' * 70}\n")


# ── Config loader ──────────────────────────────────────────────────


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


# ── VChain Pipeline (Phase 1) ─────────────────────────────────────


def run_vchain_pipeline(
    user_prompt: str,
    config: dict | None = None,
    name: str = "vchain",
    seed: int = 42,
) -> Path:
    """Run the full VChain pipeline: reasoning → LoRA tune → video generation."""
    config = config or load_config()

    tracker = PipelineTracker([
        ("A", "Stage A: CoT Reasoning"),
        ("B", "Stage B: LoRA Tuning"),
        ("C", "Stage C: Video Gen"),
    ])

    # ── Stage A: Visual Thought Reasoning ──
    tracker.start("A")
    try:
        chain = reason_visual_thoughts(user_prompt, config=config, name=name)
        tracker.done("A", f"{len(chain.visual_thoughts)} keyframes generated")
    except Exception as e:
        tracker.fail("A", str(e))
        raise

    # ── Stage B: Sparse Inference-Time Tuning ──
    tracker.start("B")
    try:
        lora_path = sparse_tune(chain, config=config, name=name)
        tracker.done("B", f"LoRA saved: {lora_path.name}")
    except Exception as e:
        tracker.fail("B", str(e))
        raise

    # ── Stage C: Video Sampling with LoRA ──
    tracker.start("C")
    try:
        video_path = generate_with_lora(
            chain, lora_path, config=config,
            output_name=f"{name}_output", seed=seed,
        )
        tracker.done("C", f"Video: {video_path}")
    except Exception as e:
        tracker.fail("C", str(e))
        raise

    return video_path


# ── Legacy Pipeline (Phase 2) ─────────────────────────────────────


def run_pipeline(
    user_prompt: str,
    config: dict | None = None,
    name: str = "pipeline",
    seed: int = 42,
) -> Path:
    """Run the Phase 2 pipeline: storyboard → conditions → video generation."""
    config = config or load_config()

    tracker = PipelineTracker([
        ("plan", "Storyboard"),
        ("cond", "Conditions"),
        ("gen", "Video Gen"),
    ])

    tracker.start("plan")
    storyboard = plan(user_prompt, config=config)
    sb_path = save_storyboard(storyboard, config=config, name=name)
    tracker.done("plan", f"{len(storyboard.keyframes)} keyframes, {len(storyboard.entities)} entities")

    tracker.start("cond")
    condition_frames = generate_conditions(storyboard, config=config, save=True)
    tracker.done("cond", f"{len(condition_frames)} frames rendered")

    tracker.start("gen")
    video_path = generate(
        prompt=storyboard.enhanced_prompt,
        config=config, seed=seed,
    )
    tracker.done("gen", f"Video: {video_path}")

    return video_path
