"""Direct-answer facet prompts used by public evaluation."""
from __future__ import annotations

from codecarena.prompts.pairwise_fr import _sample_frames  # noqa: F401  (re-export-ish)
from codecarena.registry import PROMPTS

DEFAULT_NUM_FRAMES = 7

ASPECT_PROMPT = """You are shown THREE filmstrip images, in order: REFERENCE, Reconstruction A,
Reconstruction B. A and B are codec reconstructions of the REFERENCE. Each filmstrip
is a row of frames sampled uniformly from a short video (left=earliest, right=latest).

Score EACH reconstruction (A and B) INDEPENDENTLY on 5 aspects, each in [0,1].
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
 - TEMPORAL: cross-frame stability (identity/structure drift, flicker, motion errors).
   1.0 stable; 0.6 mild flicker; 0.2 notable instability; 0.0 severe.

Score each aspect on its own merits — do NOT let one aspect stand in for the others.
First briefly justify each aspect for A and B (grounded in concrete reference evidence),
then end with EXACTLY these 10 lines (use NA only for genuinely absent aspects):
A_IDENTITY: <0-1|NA>
A_OBJECTS: <0-1|NA>
A_TEXT: <0-1|NA>
A_TEXTURE: <0-1|NA>
A_TEMPORAL: <0-1|NA>
B_IDENTITY: <0-1|NA>
B_OBJECTS: <0-1|NA>
B_TEXT: <0-1|NA>
B_TEXTURE: <0-1|NA>
B_TEMPORAL: <0-1|NA>
"""


@PROMPTS.register("pairwise_aspect_frames")
def build_pairwise_aspect_frames(record: dict, num_frames: int = DEFAULT_NUM_FRAMES) -> list[dict]:
    """REF/A/B each as a strip of {"type":"image"} placeholders (filled by the
    images column via load_frames, 3*num_frames), then the aspect-scoring prompt."""
    content: list[dict] = []
    for label in ("REFERENCE", "Reconstruction A", "Reconstruction B"):
        content.append({"type": "text", "text": f"{label} ({num_frames} frames):"})
        content.extend({"type": "image"} for _ in range(num_frames))
    content.append({"type": "text", "text": ASPECT_PROMPT})
    return [{"role": "user", "content": content}]


SINGLE_ASPECT_PROMPT = """You are shown TWO filmstrip images, in order: REFERENCE and RECONSTRUCTION
(a codec reconstruction of the REFERENCE). Each filmstrip is a row of frames sampled
uniformly from a short video. Score how well the RECONSTRUCTION preserves the
REFERENCE's CORRECT, RECOGNIZABLE information on 5 aspects, each in [0,1]. Output NA for
an aspect ABSENT from the reference (no readable text -> TEXT NA; no people/animal faces
-> IDENTITY NA). Neither unrecognizable blur/collapse NOR hallucinated/wrong content
earns credit; faithful content (crisp OR honestly soft but still correct) scores high.

ASPECTS (0-1; NA if absent):
 - IDENTITY: faces/identity. 1.0 faithful; 0.6 honest blur, not contradicted; 0.2 distorted/uncanny; 0.0 replaced or dissolved.
 - OBJECTS: category/count/shape/layout. 1.0 correct&clear; 0.6 soft/merged; 0.2 partly collapsed/wrong; 0.0 dissolved or changed/invented.
 - TEXT: text/digits/logos. 1.0 correct&legible; 0.6 blurred not wrong; 0.2 partly wrong; 0.0 different/garbled.
 - TEXTURE: reference-matching high-frequency detail. 1.0 preserved; 0.6 partially blurred; 0.2 mostly blurred; 0.0 smeared/hallucinated.
 - TEMPORAL: cross-frame stability. 1.0 stable; 0.6 mild flicker; 0.2 notable instability; 0.0 severe.

Score each aspect on its own merits. First briefly justify each, then end with EXACTLY:
IDENTITY: <0-1|NA>
OBJECTS: <0-1|NA>
TEXT: <0-1|NA>
TEXTURE: <0-1|NA>
TEMPORAL: <0-1|NA>
"""


def build_single_aspect_frames(num_frames: int = DEFAULT_NUM_FRAMES) -> list[dict]:
    """REFERENCE + RECONSTRUCTION filmstrips (2*num_frames image placeholders) + scorer."""
    content: list[dict] = []
    for label in ("REFERENCE", "RECONSTRUCTION"):
        content.append({"type": "text", "text": f"{label} ({num_frames} frames):"})
        content.extend({"type": "image"} for _ in range(num_frames))
    content.append({"type": "text", "text": SINGLE_ASPECT_PROMPT})
    return [{"role": "user", "content": content}]
