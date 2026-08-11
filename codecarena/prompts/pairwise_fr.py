"""Pairwise full-reference prompts and frame loading."""

from __future__ import annotations

from codecarena.registry import PROMPTS

PAIRWISE_PROMPT_V2 = """You are comparing an original video against two codec reconstructions of it.
You will see three videos in this order: REFERENCE, Reconstruction A, Reconstruction B.

You will give a single integer rating in [-5, +5]:
  negative => A is relatively better, positive => B is relatively better, 0 => tie.
  |rating| = 1: barely-perceptible preference. 3: clear preference.
  5: one reconstruction is obviously and severely better (e.g. semantic failure vs faithful).
Be sparing with magnitudes 4 and 5.

Pay close attention to ALL regions of the frame. Specifically examine:
  - Every person's FACE (identity, expression, facial features — front, side, and small faces)
  - Any TEXT or signage (readability, letter integrity)
  - Fine structural details (spiral patterns, railings, hair strands, fabric texture)
  - Background objects and spatial layout

What to weigh, in order of importance:
  1. SEMANTIC fidelity — identity of people preserved? Objects present and correct?
     Text readable? Spatial layout intact? Actions/motions preserved?
     A change here is the most serious distortion.
  2. TEMPORAL stability — flicker, identity drift across frames, motion incoherence,
     ghosting. Hallucination over time is penalised even if single frames look OK.
  3. PERCEPTUAL quality — sharpness, color accuracy, blocking, blur.
     Pure texture simplification (e.g. smoother wall) WITHOUT semantic change is mild.

Treat A and B symmetrically. Do not let presentation order bias you.

Provide a few sentences of visual justification grounded in specific evidence
(which face, which object, what changed), then conclude with exactly these lines:
RATING: <integer in [-5, 5]>
CONFIDENCE: <integer in [1, 5]>
SEMANTIC_FAIL_A: <yes|no>
SEMANTIC_FAIL_B: <yes|no>
"""

DEFAULT_NUM_FRAMES = 7


@PROMPTS.register("pairwise_fr")
def build_pairwise_fr(record: dict, num_frames: int = DEFAULT_NUM_FRAMES) -> list[dict]:
    """Native-video builder: three videos (ref, A, B) + the V2 prompt.

    ``num_frames`` is accepted for a uniform builder signature but unused on the
    native-video path (kept for backends that support video; TRL does not).
    """
    content = [
        {"type": "text", "text": "REFERENCE video:"},
        {"type": "video", "video": record["ref_path"]},
        {"type": "text", "text": "Reconstruction A:"},
        {"type": "video", "video": record["a_path"]},
        {"type": "text", "text": "Reconstruction B:"},
        {"type": "video", "video": record["b_path"]},
        {"type": "text", "text": PAIRWISE_PROMPT_V2},
    ]
    return [{"role": "user", "content": content}]


def _sample_frames(path: str, num_frames: int):
    """Evenly sample ``num_frames`` PIL frames from a video using PyAV. Lazy
    import so the pure-Python data/reward tests don't need the media stack.

    Always returns EXACTLY ``num_frames`` images (last frame repeated if the clip
    is shorter), so the placeholder count in the prompt always matches the image
    count TRL binds. Raises a clear error on a missing/corrupt/empty video rather
    than failing cryptically deep inside the processor.
    """
    import os

    import av

    if not os.path.exists(path):
        raise FileNotFoundError(f"video not found: {path}")
    try:
        with av.open(path) as container:
            frames = [f.to_image() for f in container.decode(video=0)]
    except Exception as e:  # noqa: BLE001 - re-raise with the offending path
        raise RuntimeError(f"failed to decode video {path}: {e}") from e
    n = len(frames)
    if n == 0:
        raise RuntimeError(f"video has 0 decodable frames: {path}")
    idx = [round(i * (n - 1) / max(1, num_frames - 1)) for i in range(num_frames)]
    return [frames[i] for i in idx]


@PROMPTS.register("pairwise_fr_frames")
def build_pairwise_fr_frames(record: dict, num_frames: int = DEFAULT_NUM_FRAMES) -> list[dict]:
    """Each video as a strip of ``{"type": "image"}`` *placeholders* (no payload).

    This is the canonical TRL VLM ``prompt`` format: placeholders here are filled,
    in order, from the row's separate ``images`` column (see :func:`load_frames`).
    Used because TRL's GRPOTrainer has no native video path — it collects
    ``image`` parts only.
    """
    content: list[dict] = []
    for label in ("REFERENCE", "Reconstruction A", "Reconstruction B"):
        content.append({"type": "text", "text": f"{label} ({num_frames} frames):"})
        content.extend({"type": "image"} for _ in range(num_frames))
    content.append({"type": "text", "text": PAIRWISE_PROMPT_V2})
    return [{"role": "user", "content": content}]


def load_frames(record: dict, num_frames: int = DEFAULT_NUM_FRAMES) -> list:
    """Flat ordered list of PIL frames (ref, then A, then B) for a record.

    Order matches the placeholder order in :func:`build_pairwise_fr_frames`, so
    TRL fills them correctly. Returns ``3 * num_frames`` images.
    """
    images = []
    for key in ("ref_path", "a_path", "b_path"):
        images.extend(_sample_frames(record[key], num_frames))
    return images
