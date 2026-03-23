"""Pydantic models shared across all pipeline stages."""

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """A bounding box for an entity at a specific keyframe."""
    entity_id: str = Field(description="Unique consistency ID, e.g. 'cat_1'")
    label: str = Field(description="Human-readable label, e.g. 'orange tabby cat'")
    x: float = Field(ge=0, le=1, description="Normalized top-left x coordinate (0-1)")
    y: float = Field(ge=0, le=1, description="Normalized top-left y coordinate (0-1)")
    width: float = Field(ge=0, le=1, description="Normalized width (0-1)")
    height: float = Field(ge=0, le=1, description="Normalized height (0-1)")


class KeyFrame(BaseModel):
    """A single keyframe in the storyboard with entity positions."""
    timestamp: float = Field(ge=0, description="Seconds from start (e.g. 0.0, 1.5, 3.0)")
    frame_index: int = Field(ge=0, description="Mapped frame number (0-80 for 81 frames)")
    description: str = Field(description="Scene description at this moment")
    bounding_boxes: list[BoundingBox] = Field(description="Entity positions at this keyframe")


class Storyboard(BaseModel):
    """Complete storyboard output from the LLM CoT planner."""
    prompt: str = Field(description="Original user prompt")
    background: str = Field(description="Global background/scene description")
    entities: list[str] = Field(description="List of unique entity IDs for consistency tracking")
    keyframes: list[KeyFrame] = Field(description="Ordered keyframes with entity positions")
    enhanced_prompt: str = Field(description="CoT-refined prompt optimized for Wan video generation")


# ── VChain schemas ──────────────────────────────────────────────────


class VisualThought(BaseModel):
    """A single keyframe in the Chain of Visual Thoughts."""
    index: int = Field(ge=0, description="0-based position in the chain")
    caption: str = Field(description="Textual thought describing this keyframe")
    concise_caption: str = Field(default="", description="Short version (used only for the first frame)")
    image_path: str = Field(default="", description="Path to the generated keyframe image")
    is_terminal: bool = Field(default=False, description="Whether this is the last keyframe")


class InitialReasoning(BaseModel):
    """Structured output from the initial Gemini reasoning step."""
    context_frame: str = Field(description="Richly detailed prompt for the first keyframe image")
    concise_prompt: str = Field(description="One-sentence summary of the initial scene")
    consequences: str = Field(description="Inferred causal chain of physical outcomes")


class NextFramePrediction(BaseModel):
    """Structured output from iterative keyframe prediction."""
    keyframe_description: str = Field(description="Detailed description of the next keyframe as a still image")
    is_terminal: bool = Field(description="True if this is the last meaningful keyframe")


class ChainOfThoughts(BaseModel):
    """Complete output from VChain Visual Thought Reasoning."""
    user_prompt: str = Field(description="Original user prompt")
    consequences: str = Field(description="Inferred causal chain of events")
    visual_thoughts: list[VisualThought] = Field(description="3-6 keyframe image+caption pairs")
    concat_prompt: str = Field(default="", description="All textual thoughts joined with 'Then'")


# ── Phase 2: Spatial Importance Maps ───────────────────────────────


class EntityRegion(BaseModel):
    """An entity's spatial location and motion status in the importance grid."""
    rows: list[int] = Field(description="Grid rows occupied by this entity")
    cols: list[int] = Field(description="Grid columns occupied by this entity")
    status: str = Field(description="Motion status: moving_left, stationary, falling, etc.")


class SpatialImportanceMap(BaseModel):
    """8x14 binary grid marking dynamic (1) vs static (0) regions for a keyframe.

    Grid dimensions match Wan2.1 latent space:
      480px / 8 (VAE) / 8 (coarse) ≈ 8 rows
      832px / 8 (VAE) / 8 (coarse) ≈ 14 cols (rounded up from 13)
    """
    reasoning: str = Field(description="2-3 sentences explaining spatial layout and motion zones")
    grid: list[list[int]] = Field(description="8x14 binary grid: 1=dynamic, 0=static")
    dynamic_pct: int = Field(ge=0, le=100, description="Percentage of cells marked dynamic")
    entities: dict[str, EntityRegion] = Field(
        default_factory=dict,
        description="Entity name → grid region + motion status"
    )
