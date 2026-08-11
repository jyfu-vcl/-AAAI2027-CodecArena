"""Variable-frame dataset construction for image and video training."""
from __future__ import annotations

import random

from codecarena.parsing_aspect import ASPECTS
from codecarena.prompts.pairwise_fr import load_frames
from codecarena.registry import PROMPTS

DEFAULT_VARIABLE_FRAMES = [1, 3, 5, 7]
_TEMPORAL_IDX = ASPECTS.index("temporal")   # 4

ASPECT_PROMPT_IMAGE = """You are shown THREE images, in order: REFERENCE, Reconstruction A,
Reconstruction B. A and B are codec reconstructions of the REFERENCE (a single still frame).

Score EACH reconstruction (A and B) INDEPENDENTLY on the aspects below, each in [0,1].
Output NA for an aspect that is ABSENT from the reference (e.g. no readable text -> TEXT
is NA; no people/animal faces -> IDENTITY is NA). Judge faithfulness to the reference:
neither unrecognizable blur/collapse NOR hallucinated/wrong content deserves credit;
faithful content (crisp OR honestly soft but still correct) scores high.

ASPECTS (score 0-1; NA if absent from the reference):
 - IDENTITY: people/animal faces & identity. 1.0 faithful identity; 0.8 recognizable but
   soft; 0.6 honest blur, identity uncertain but not contradicted; 0.2 distorted/uncanny
   (identity drift); 0.0 replaced by a different person OR dissolved into a blob.
 - OBJECTS: object category/count/shape/pose/layout. 1.0 all correct & clear; 0.6
   recognizable but soft/merged; 0.2 partially collapsed or mildly wrong; 0.0 dissolved
   into blobs OR category/count changed / invented objects.
 - TEXT: readable text/digits/logos. 1.0 correct & legible; 0.6 blurred but not wrong
   characters; 0.2 partly wrong; 0.0 confidently different/garbled.
 - TEXTURE: reference-matching high-frequency detail across the whole frame. 1.0 preserved;
   0.6 partially blurred; 0.2 mostly blurred away; 0.0 smeared away OR hallucinated texture.
 - TEMPORAL: NOT assessable on a single still image -> always output NA.

Score each aspect on its own merits — do NOT let one aspect stand in for the others.
First briefly justify each aspect for A and B (grounded in concrete reference evidence),
then end with EXACTLY these 10 lines (TEMPORAL must be NA; use NA also for genuinely
absent aspects):
A_IDENTITY: <0-1|NA>
A_OBJECTS: <0-1|NA>
A_TEXT: <0-1|NA>
A_TEXTURE: <0-1|NA>
A_TEMPORAL: NA
B_IDENTITY: <0-1|NA>
B_OBJECTS: <0-1|NA>
B_TEXT: <0-1|NA>
B_TEXTURE: <0-1|NA>
B_TEMPORAL: NA
"""


@PROMPTS.register("pairwise_aspect_image")
def build_pairwise_aspect_image(record: dict, num_frames: int = 1) -> list[dict]:
    """REF/A/B each as ONE {"type":"image"} placeholder (filled by load_frames(.,1) ->
    3 images) + the single-image aspect prompt. ``num_frames`` is accepted for a uniform
    builder signature but a single still is always used."""
    content: list[dict] = []
    for label in ("REFERENCE", "Reconstruction A", "Reconstruction B"):
        content.append({"type": "text", "text": f"{label} (single still image):"})
        content.append({"type": "image"})
    content.append({"type": "text", "text": ASPECT_PROMPT_IMAGE})
    return [{"role": "user", "content": content}]


def _mask_temporal_absent(asp) -> list:
    """Mask temporal supervision for a still image."""
    out = list(asp) if asp is not None else asp
    if out is not None and len(out) > _TEMPORAL_IDX:
        out[_TEMPORAL_IDX] = -1.0
    return out


def build_dataset_variable(records: list[dict], prompt_builder: str,
                           variable_frames=None, seed: int = 0,
                           image_prompt_builder: str = "pairwise_aspect_image"):
    """Build a lazy dataset with one sampled frame count per batch."""
    from datasets import Dataset

    variable_frames = list(variable_frames or DEFAULT_VARIABLE_FRAMES)
    if not variable_frames:
        raise ValueError("variable_frames must be a non-empty list, e.g. [1,3,5,7]")
    base_build = PROMPTS.get(prompt_builder)
    image_build = PROMPTS.get(image_prompt_builder)
    rng = random.Random(seed)
    ds = Dataset.from_list(records)

    def transform(batch: dict) -> dict:
        n = len(batch["ref_path"])
        k = rng.choice(variable_frames)
        rows = [{c: batch[c][i] for c in batch} for i in range(n)]
        out = {c: batch[c] for c in batch}
        if k == 1:
            out["prompt"] = [image_build(r, 1) for r in rows]
            out["images"] = [load_frames(r, 1) for r in rows]
            if "aspect_a" in out:
                out["aspect_a"] = [_mask_temporal_absent(a) for a in batch["aspect_a"]]
            if "aspect_b" in out:
                out["aspect_b"] = [_mask_temporal_absent(b) for b in batch["aspect_b"]]
        else:
            out["prompt"] = [base_build(r, k) for r in rows]
            out["images"] = [load_frames(r, k) for r in rows]
        out["num_frames"] = [k] * n
        return out

    return ds.with_transform(transform)
