"""Stage 1: LLM CoT Planner.

Two modes:
  - plan()                    → Storyboard (Phase 2, bounding-box layout)
  - reason_visual_thoughts()  → ChainOfThoughts (Phase 1, VChain replication)
"""

import os
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

from .schemas import (
    ChainOfThoughts,
    InitialReasoning,
    NextFramePrediction,
    SpatialImportanceMap,
    Storyboard,
    VisualThought,
)

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
SYSTEM_PROMPT_PATH = PROMPTS_DIR / "cot_system_prompt.txt"

# ── VChain system prompts (adapted from paper Figures 7 & 8) ────────

INITIAL_REASONING_PROMPT = """\
You are given a text prompt that describes a video. Perform the following tasks:

1. Infer the objects/people/elements present in the scene, the camera perspective, \
and spatial relationships between objects, including details not explicitly mentioned.

2. Create a "Context Frame": a detailed, movie-like description of the INITIAL state \
of the scene, BEFORE any action occurs. It must NOT foreshadow the prompt. \
Given "A man throws a ball", the context frame should show a man holding a ball at \
his side, not mid-throw. Write it as a still image description.

3. Create a "Concise Prompt": a short, one-sentence description of the context frame.

4. Infer a sequence of consequences/changes from the text prompt, even if not \
explicitly mentioned. Use assertive language to clearly describe changes in \
appearance, shape, color, size, and position. Describe the full causal chain \
from start to end state.

Example:
Input Prompt: "A cat pushes a glass of water off a table."
Context Frame: A side view of a sleek tabby cat sitting upright on a wooden table \
in a kitchen. A glass of water is placed precariously at the very edge of the table. \
The cat gazes intently at the glass, its tail curled around its body. The camera is \
at mid-height, framing the cat, table, glass, and floor clearly.
Concise Prompt: A cat sits next to a glass of water on a table.
Consequences: The cat will touch the glass of water, causing it to tip over the edge \
of the table and fall towards the ground. The glass will hit the ground and shatter. \
Water will spill everywhere and glass shards will scatter on the floor."""

NEXT_FRAME_PROMPT = """\
You are given an input prompt describing a video, a sequence of keyframes depicting \
key moments so far, and a hint describing what happens throughout the video.

Predict the NEXT keyframe in the sequence. Rules:
- A keyframe is a still image capturing the start, peak, end, or consequence of an event.
- The next keyframe MUST depict ONLY ONE of: start, peak, end, or consequence — never a combination.
- Predict what happens within the next few seconds, don't skip too far ahead.
- If the next moment involves contact between objects, they must be touching.
- Use absolute positions, NOT relative/comparative language (avoid "towards", "away from").
- Use spatial prepositions (inside of, on top of, below) to clarify object relationships.
- Describe the keyframe as a still image — avoid "about to" or "going to".

Return True for is_terminal if this is the last meaningful keyframe, otherwise False.

Example:
Input Prompt: "A cat pushes a glass of water off a table"
Hint: The glass will fall off, shatter on the floor, water spills everywhere.
Keyframe 1: A cat sits on a table next to a glass of water at the edge.
Next Keyframe: The cat's paw is touching the glass of water on the table.
is_terminal: False"""


# ── Phase 2: Spatial Importance Map prompt ────────────────────────

SPATIAL_IMPORTANCE_PROMPT = """\
You are a video generation director. Given a keyframe description from a video storyboard, \
your task is to predict which spatial regions of the frame contain DYNAMIC content (moving \
entities, interactions, state changes) vs STATIC background (walls, sky, floor, furniture \
that does not move).

The video frame is 832 pixels wide x 480 pixels tall. You must output an 8x14 grid where:
- Each cell covers approximately 60x59 pixels of the frame
- Row 0 is the TOP of the frame, Row 7 is the BOTTOM
- Column 0 is the LEFT edge, Column 13 is the RIGHT edge

For each cell, output:
- 1 = DYNAMIC: this region contains a moving entity, an object that will change state \
(deform, break, melt, ignite, fall), a contact/interaction zone, or a region where \
significant motion will occur in the next few seconds
- 0 = STATIC: this region contains unchanging background (walls, sky, table surface, \
floor with no activity, distant scenery)

Rules:
1. Entities that MOVE or CHANGE must be marked 1, plus a 1-cell padding around them \
(motion blur, shadows, particles extend beyond the object boundary).
2. The GROUND/SURFACE directly below a falling or moving object should be marked 1 \
(it is the impact/landing zone).
3. Regions where particles, liquid, or debris will scatter should be marked 1.
4. Completely static background (distant walls, sky, ceiling) should be marked 0.
5. When in doubt, mark 1 — false negatives (missing dynamic regions) are worse than \
false positives (over-marking static regions).
6. Typically 20-50% of cells should be marked 1. Pure background scenes -> ~10%. \
High-action scenes -> ~60%.

Example:
Keyframe: "A red rubber ball is flying through the air towards a concrete wall. \
A glass bottle sits on a ledge near the wall."
Consequences: "The ball hits the wall, rebounds, strikes the bottle, bottle shatters."

Reasoning: The ball occupies mid-left area (rows 2-4, cols 3-6) and is moving right. \
The wall is on the right side (cols 11-13). The bottle is on the ledge near the wall \
(rows 5-6, cols 10-12). The ground below (rows 7, cols 8-13) is the debris/shatter zone. \
The sky/ceiling (row 0) and left floor (row 7, cols 0-4) are static.

Output format — return ONLY a JSON object with these fields:
{
  "reasoning": "<2-3 sentences explaining where dynamic entities are and why>",
  "grid": [
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,1,1,1,1,0,0,0,0,0,0,0],
    [0,0,0,1,1,1,1,0,0,0,0,0,0,0],
    [0,0,0,1,1,1,0,0,0,0,0,1,1,1],
    [0,0,0,0,0,0,0,0,0,0,1,1,1,1],
    [0,0,0,0,0,0,0,0,0,0,1,1,1,1],
    [0,0,0,0,0,0,0,0,1,1,1,1,1,1]
  ],
  "dynamic_pct": 25,
  "entities": {
    "rubber_ball": {"rows": [2,3], "cols": [3,4,5,6], "status": "moving_right"},
    "glass_bottle": {"rows": [5,6], "cols": [10,11,12], "status": "stationary_but_will_break"},
    "debris_zone": {"rows": [7], "cols": [8,9,10,11,12,13], "status": "future_impact"}
  }
}"""


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# ── Phase 2: Storyboard planning (existing) ─────────────────────────


def plan(user_prompt: str, config: dict | None = None) -> Storyboard:
    """Send user prompt to Gemini and return a structured Storyboard."""
    config = config or load_config()
    llm_cfg = config["llm"]

    client = _get_client()
    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")

    response = client.models.generate_content(
        model=llm_cfg["model"],
        contents=f"{system_prompt}\n\nUser prompt: {user_prompt}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Storyboard,
            temperature=llm_cfg["temperature"],
            max_output_tokens=llm_cfg["max_output_tokens"],
        ),
    )

    storyboard = Storyboard.model_validate_json(response.text)
    return storyboard


def save_storyboard(storyboard: Storyboard, config: dict | None = None, name: str = "storyboard") -> Path:
    """Save storyboard JSON to outputs/storyboards/."""
    config = config or load_config()
    out_dir = ROOT / config["paths"]["storyboards_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.json"
    out_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")
    return out_path


# ── Phase 1: VChain Visual Thought Reasoning ────────────────────────


def _initial_reasoning(client: genai.Client, user_prompt: str, config: dict) -> InitialReasoning:
    """Step A1: Reason about the scene and infer consequences."""
    llm_cfg = config["llm"]

    response = client.models.generate_content(
        model=llm_cfg["model"],
        contents=f"{INITIAL_REASONING_PROMPT}\n\nInput Prompt: \"{user_prompt}\"",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=InitialReasoning,
            temperature=llm_cfg["temperature"],
            max_output_tokens=llm_cfg["max_output_tokens"],
        ),
    )

    return InitialReasoning.model_validate_json(response.text)


def _generate_keyframe_image(
    client: genai.Client,
    prompt: str,
    save_path: Path,
    config: dict,
) -> Path:
    """Generate a keyframe image using Gemini Imagen and save to disk."""
    vchain_cfg = config["vchain"]

    response = client.models.generate_images(
        model=vchain_cfg["imagen_model"],
        prompt=prompt,
        config=types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio=vchain_cfg.get("imagen_aspect_ratio", "16:9"),
            output_mime_type="image/png",
        ),
    )

    if not response.generated_images:
        raise RuntimeError(f"Imagen returned no images. Prompt may have been blocked.")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    response.generated_images[0].image.save(str(save_path))
    return save_path


def _predict_next_frame(
    client: genai.Client,
    user_prompt: str,
    consequences: str,
    chain_so_far: list[VisualThought],
    chain_images: list[Path],
    config: dict,
) -> NextFramePrediction:
    """Step A3: Predict the next keyframe using multimodal Gemini (text + images)."""
    llm_cfg = config["llm"]

    # Build the keyframe summary text
    kf_descriptions = "\n".join(
        f"Keyframe {vt.index + 1}: {vt.caption}" for vt in chain_so_far
    )

    text_part = (
        f"{NEXT_FRAME_PROMPT}\n\n"
        f"Input Prompt: \"{user_prompt}\"\n"
        f"Hint: {consequences}\n\n"
        f"Keyframes so far:\n{kf_descriptions}\n\n"
        f"The images below show the keyframes in order. "
        f"Predict the next keyframe."
    )

    # Build multimodal content: text + all previous keyframe images
    content_parts: list = [text_part]
    for img_path in chain_images:
        img = Image.open(img_path)
        content_parts.append(img)

    response = client.models.generate_content(
        model=llm_cfg["model"],
        contents=content_parts,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=NextFramePrediction,
            temperature=llm_cfg["temperature"],
            max_output_tokens=llm_cfg["max_output_tokens"],
        ),
    )

    return NextFramePrediction.model_validate_json(response.text)


# ── Phase 2: Spatial Importance Map generation ───────────────────


def _generate_importance_map(
    client: genai.Client,
    keyframe_description: str,
    consequences: str,
    config: dict,
) -> SpatialImportanceMap:
    """Generate an 8x14 spatial importance map for a single keyframe.

    Uses Gemini to predict dynamic vs static regions based on the
    keyframe description and causal consequences. This is a Phase 2
    extension — called optionally alongside Stage A keyframe generation.
    """
    import json as _json

    llm_cfg = config["llm"]

    # Retry up to 3 times on JSON parse failures (Gemini sometimes truncates)
    max_retries = 3
    raw = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=llm_cfg["model"],
                contents=(
                    f"{SPATIAL_IMPORTANCE_PROMPT}\n\n"
                    f"Keyframe: \"{keyframe_description}\"\n"
                    f"Consequences: \"{consequences}\"\n\n"
                    f"Output the JSON object:"
                ),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,  # Lower temp for spatial precision
                    max_output_tokens=8192,  # Extra room — Gemini 2.5 Flash thinking tokens eat budget
                ),
            )
            raw = _json.loads(response.text)
            break
        except (_json.JSONDecodeError, Exception) as e:
            if attempt < max_retries - 1:
                print(f"      [RETRY {attempt+1}/{max_retries}] JSON parse failed: {e}")
                import time as _time
                _time.sleep(2)
            else:
                print(f"      [WARN] All retries failed, using empty map: {e}")
                raw = {"reasoning": "Failed to parse", "grid": [], "entities": {}}

    # Validate grid dimensions — pad/truncate to exactly 8x14
    grid = raw.get("grid", [])
    while len(grid) < 8:
        grid.append([0] * 14)
    grid = grid[:8]
    for i in range(8):
        row = grid[i] if i < len(grid) else []
        while len(row) < 14:
            row.append(0)
        grid[i] = [int(bool(c)) for c in row[:14]]  # Clamp to 0/1

    # Compute actual dynamic percentage
    total = 8 * 14
    dynamic_count = sum(sum(row) for row in grid)
    dynamic_pct = round(100 * dynamic_count / total)

    # Parse entities
    from .schemas import EntityRegion
    entities = {}
    for name, info in raw.get("entities", {}).items():
        if isinstance(info, dict):
            entities[name] = EntityRegion(
                rows=info.get("rows", []),
                cols=info.get("cols", []),
                status=info.get("status", "unknown"),
            )

    return SpatialImportanceMap(
        reasoning=raw.get("reasoning", ""),
        grid=grid,
        dynamic_pct=dynamic_pct,
        entities=entities,
    )


def generate_importance_maps(
    chain: ChainOfThoughts,
    config: dict | None = None,
    name: str = "vchain",
) -> list[SpatialImportanceMap]:
    """Generate spatial importance maps for all keyframes in a chain.

    This is a standalone Phase 2 function — can be called after Stage A
    completes, without modifying or re-running Stage A itself.

    Returns list of SpatialImportanceMap, one per keyframe.
    Saves to outputs/visual_thoughts/<name>/importance_maps.json
    """
    import json as _json

    config = config or load_config()
    out_dir = ROOT / config["paths"]["visual_thoughts_dir"] / name
    out_dir.mkdir(parents=True, exist_ok=True)

    client = _get_client()
    maps = []

    print(f"  [Phase2-M2.1] Generating importance maps for {len(chain.visual_thoughts)} keyframes...")

    for vt in chain.visual_thoughts:
        print(f"    Keyframe {vt.index}: {vt.caption[:80]}...")
        imp_map = _generate_importance_map(
            client,
            keyframe_description=vt.caption,
            consequences=chain.consequences,
            config=config,
        )
        maps.append(imp_map)
        print(f"    -> {imp_map.dynamic_pct}% dynamic, {len(imp_map.entities)} entities tracked")

    # Save alongside chain data
    maps_data = [m.model_dump() for m in maps]
    maps_path = out_dir / "importance_maps.json"
    maps_path.write_text(_json.dumps(maps_data, indent=2), encoding="utf-8")
    print(f"  [Phase2-M2.1] Saved: {maps_path.name}")

    return maps


# ── Phase 1: VChain Visual Thought Reasoning (main entry point) ──


def reason_visual_thoughts(
    user_prompt: str,
    config: dict | None = None,
    name: str = "vchain",
    generate_maps: bool = False,
) -> ChainOfThoughts:
    """Full VChain Visual Thought Reasoning pipeline.

    Returns a ChainOfThoughts with 3-6 keyframe images + captions.

    Args:
        generate_maps: If True (Phase 2), also generate spatial importance
            maps for each keyframe and save to importance_maps.json.
            Default False — Phase 1 behavior is unchanged.
    """
    config = config or load_config()
    vchain_cfg = config["vchain"]
    max_keyframes = vchain_cfg.get("max_keyframes", 6)
    out_dir = ROOT / config["paths"]["visual_thoughts_dir"] / name
    out_dir.mkdir(parents=True, exist_ok=True)

    client = _get_client()

    # ── Step A1: Initial reasoning ──
    print("  [A1] Reasoning about scene and consequences...")
    reasoning = _initial_reasoning(client, user_prompt, config)
    print(f"       Consequences: {reasoning.consequences[:120]}...")

    # ── Step A2: Generate first keyframe image ──
    print("  [A2] Generating first keyframe image...")
    img_path_0 = out_dir / f"{name}_0.png"
    _generate_keyframe_image(client, reasoning.context_frame, img_path_0, config)
    print(f"       Saved: {img_path_0.name}")

    chain: list[VisualThought] = [
        VisualThought(
            index=0,
            caption=reasoning.concise_prompt,
            concise_caption=reasoning.concise_prompt,
            image_path=str(img_path_0),
            is_terminal=False,
        )
    ]
    chain_images: list[Path] = [img_path_0]

    # ── Step A3: Iteratively generate subsequent keyframes ──
    for i in range(1, max_keyframes):
        print(f"  [A3] Predicting keyframe {i + 1}...")

        # Rate limit: Imagen free tier = 2 IPM, be safe
        time.sleep(2)

        prediction = _predict_next_frame(
            client, user_prompt, reasoning.consequences,
            chain, chain_images, config,
        )
        print(f"       Description: {prediction.keyframe_description[:100]}...")
        print(f"       Terminal: {prediction.is_terminal}")

        # Generate image for this keyframe
        img_path = out_dir / f"{name}_{i}.png"
        time.sleep(2)  # Rate limit buffer
        _generate_keyframe_image(client, prediction.keyframe_description, img_path, config)
        print(f"       Saved: {img_path.name}")

        chain.append(VisualThought(
            index=i,
            caption=prediction.keyframe_description,
            image_path=str(img_path),
            is_terminal=prediction.is_terminal,
        ))
        chain_images.append(img_path)

        if prediction.is_terminal:
            break

    # ── Step A4: Build concatenated prompt ──
    concat_prompt = ". Then ".join(vt.caption for vt in chain) + "."

    result = ChainOfThoughts(
        user_prompt=user_prompt,
        consequences=reasoning.consequences,
        visual_thoughts=chain,
        concat_prompt=concat_prompt,
    )

    # Save chain metadata
    meta_path = out_dir / f"{name}_chain.json"
    meta_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    print(f"  [A4] Chain saved: {meta_path.name}")
    print(f"       Total keyframes: {len(chain)}")
    print(f"       Concat prompt: {concat_prompt[:150]}...")

    # ── Optional Phase 2: Generate spatial importance maps ──
    if generate_maps:
        print("  [A5] Generating spatial importance maps (Phase 2)...")
        generate_importance_maps(result, config=config, name=name)

    return result
