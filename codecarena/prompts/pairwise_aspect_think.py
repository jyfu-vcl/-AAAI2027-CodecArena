"""Structured-reasoning prompts for facet scoring."""
from __future__ import annotations

from codecarena.registry import PROMPTS

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)

_RUBRIC = """ASPECTS (score 0-1; NA if absent from the reference):
 - IDENTITY: people/animal faces & identity. 1.0 faithful identity; 0.8 recognizable but
   soft; 0.6 honest blur, identity uncertain but not contradicted; 0.2 distorted/uncanny
   (identity drift); 0.0 replaced by a different person OR dissolved into a blob.
 - OBJECTS: object category/count/shape/pose/layout. 1.0 all correct & clear; 0.6
   recognizable but soft/merged; 0.2 partially collapsed or mildly wrong; 0.0 dissolved
   into blobs OR category/count changed / invented objects.
 - TEXT: readable text/digits/logos. 1.0 correct & legible; 0.6 blurred but not wrong
   characters; 0.2 partly wrong; 0.0 confidently different/garbled.
 - TEXTURE: reference-matching high-frequency detail across the whole frame. 1.0 preserved;
   0.6 partially blurred; 0.2 mostly blurred away; 0.0 smeared away OR hallucinated texture."""

_TEMPORAL_CLIP = """ - TEMPORAL: cross-frame stability (identity/structure drift, flicker, motion errors).
   1.0 stable; 0.6 mild flicker; 0.2 notable instability; 0.0 severe."""

_LINES = """A_IDENTITY: <0-1|NA>
A_OBJECTS: <0-1|NA>
A_TEXT: <0-1|NA>
A_TEXTURE: <0-1|NA>
A_TEMPORAL: <0-1|NA>
B_IDENTITY: <0-1|NA>
B_OBJECTS: <0-1|NA>
B_TEXT: <0-1|NA>
B_TEXTURE: <0-1|NA>
B_TEMPORAL: <0-1|NA>"""

_LINES_IMG = """A_IDENTITY: <0-1|NA>
A_OBJECTS: <0-1|NA>
A_TEXT: <0-1|NA>
A_TEXTURE: <0-1|NA>
A_TEMPORAL: NA
B_IDENTITY: <0-1|NA>
B_OBJECTS: <0-1|NA>
B_TEXT: <0-1|NA>
B_TEXTURE: <0-1|NA>
B_TEMPORAL: NA"""

ASPECT_PROMPT_THINK = f"""You are shown THREE filmstrip images, in order: REFERENCE, Reconstruction A,
Reconstruction B. A and B are codec reconstructions of the REFERENCE. Each filmstrip
is a row of frames sampled uniformly from a short video (left=earliest, right=latest).

Score EACH reconstruction (A and B) INDEPENDENTLY on 5 aspects, each in [0,1]. Output NA
for an aspect ABSENT from the reference. Judge faithfulness: neither unrecognizable
blur/collapse NOR hallucinated/wrong content earns credit; faithful content (crisp OR
honestly soft but still correct) scores high. Do NOT let one aspect stand in for another.

{_RUBRIC}
{_TEMPORAL_CLIP}

Put your per-aspect reasoning for BOTH A and B (grounded in concrete reference evidence:
which face, which object, what changed) inside <think> </think>. Then inside <answer>
</answer> give your final scores as EXACTLY these 10 lines and nothing else:
{_LINES}"""

ASPECT_PROMPT_IMAGE_THINK = f"""You are shown THREE images, in order: REFERENCE, Reconstruction A,
Reconstruction B. A and B are codec reconstructions of the REFERENCE (a single still frame).

Score EACH reconstruction (A and B) INDEPENDENTLY on the aspects below, each in [0,1].
Output NA for an aspect ABSENT from the reference. Judge faithfulness: neither
unrecognizable blur/collapse NOR hallucinated/wrong content earns credit; faithful content
(crisp OR honestly soft but still correct) scores high.

{_RUBRIC}
 - TEMPORAL: NOT assessable on a single still image -> always output NA.

Put your per-aspect reasoning for BOTH A and B (IDENTITY, OBJECTS, TEXT, TEXTURE; grounded
in concrete reference evidence) inside <think> </think>. Then inside <answer> </answer>
give your final scores as EXACTLY these 10 lines (TEMPORAL must be NA):
{_LINES_IMG}"""


SINGLE_ASPECT_THINK_PROMPT = f"""You are shown TWO filmstrip images, in order: REFERENCE and RECONSTRUCTION
(a codec reconstruction of the REFERENCE). Each filmstrip is a row of frames sampled
uniformly from a short video. Score how well the RECONSTRUCTION preserves the
REFERENCE's CORRECT, RECOGNIZABLE information on 5 aspects, each in [0,1]. Output NA for
an aspect ABSENT from the reference (no readable text -> TEXT NA; no people/animal faces
-> IDENTITY NA). Neither unrecognizable blur/collapse NOR hallucinated/wrong content
earns credit; faithful content (crisp OR honestly soft but still correct) scores high.

{_RUBRIC}
{_TEMPORAL_CLIP}

Put your per-aspect reasoning (grounded in concrete reference evidence: which face, which
object, what changed) inside <think> </think>. Then inside <answer> </answer> give your
final scores as EXACTLY these 5 lines and nothing else:
IDENTITY: <0-1|NA>
OBJECTS: <0-1|NA>
TEXT: <0-1|NA>
TEXTURE: <0-1|NA>
TEMPORAL: <0-1|NA>"""

# image-level (K==1) variant: single stills, TEMPORAL not assessable -> NA.
SINGLE_ASPECT_IMAGE_THINK_PROMPT = f"""You are shown TWO images, in order: REFERENCE and RECONSTRUCTION
(a codec reconstruction of the REFERENCE, a single still frame). Score how well the
RECONSTRUCTION preserves the REFERENCE's CORRECT, RECOGNIZABLE information on the aspects
below, each in [0,1]. Output NA for an aspect ABSENT from the reference. Neither
unrecognizable blur/collapse NOR hallucinated/wrong content earns credit; faithful content
(crisp OR honestly soft but still correct) scores high.

{_RUBRIC}
 - TEMPORAL: NOT assessable on a single still image -> always output NA.

Put your per-aspect reasoning (IDENTITY, OBJECTS, TEXT, TEXTURE; grounded in concrete
reference evidence) inside <think> </think>. Then inside <answer> </answer> give your
final scores as EXACTLY these 5 lines (TEMPORAL must be NA):
IDENTITY: <0-1|NA>
OBJECTS: <0-1|NA>
TEXT: <0-1|NA>
TEXTURE: <0-1|NA>
TEMPORAL: NA"""


def _sys():
    return {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}


@PROMPTS.register("pairwise_aspect_frames_think")
def build_pairwise_aspect_frames_think(record: dict, num_frames: int = 7) -> list[dict]:
    """[system(R1)], [user: REF/A/B K-frame filmstrips (3*num_frames imgs) + thinking prompt]."""
    content: list[dict] = []
    for label in ("REFERENCE", "Reconstruction A", "Reconstruction B"):
        content.append({"type": "text", "text": f"{label} ({num_frames} frames):"})
        content.extend({"type": "image"} for _ in range(num_frames))
    content.append({"type": "text", "text": ASPECT_PROMPT_THINK})
    return [_sys(), {"role": "user", "content": content}]


@PROMPTS.register("pairwise_aspect_image_think")
def build_pairwise_aspect_image_think(record: dict, num_frames: int = 1) -> list[dict]:
    """[system(R1)], [user: REF/A/B single stills (3 imgs) + image-level thinking prompt]."""
    content: list[dict] = []
    for label in ("REFERENCE", "Reconstruction A", "Reconstruction B"):
        content.append({"type": "text", "text": f"{label} (single still image):"})
        content.append({"type": "image"})
    content.append({"type": "text", "text": ASPECT_PROMPT_IMAGE_THINK})
    return [_sys(), {"role": "user", "content": content}]
