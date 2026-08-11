"""Regenerate the public image and video prompt documentation."""
from __future__ import annotations
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from codecarena.prompts.pairwise_aspect_think import (  # noqa: E402
    SYSTEM_PROMPT,
    SINGLE_ASPECT_IMAGE_THINK_PROMPT, ASPECT_PROMPT_IMAGE_THINK,   # image (still)
    SINGLE_ASPECT_THINK_PROMPT, ASPECT_PROMPT_THINK,               # video (filmstrip)
)

OUT = os.path.dirname(os.path.abspath(__file__))

USAGE_COMMON = """\
## How to use

1. **System prompt** — put `SYSTEM_PROMPT` (the R1 think/answer convention) as the `system` turn.
2. **User turn** — image placeholders **in order**, then the task prompt text:
   - *Single-reconstruction scoring*: `REFERENCE` then `RECONSTRUCTION`.
   - *Pairwise A/B*: `REFERENCE`, then `Reconstruction A`, then `Reconstruction B`.
3. **Opening `<think>` (family-specific):**
   - **Qwen3-VL-8B-Instruct** does **not** open `<think>` on its own — **prefill `"<think>\\n"`**
     onto the assistant generation prompt (append it after `<|im_start|>assistant\\n`).
   - **Qwen2.5-VL-7B-Instruct** self-opens `<think>` from the system prompt — **no prefill**.
4. **Decoding** — greedy, `max_new_tokens=1024` (room for the `<think>` trace + score lines).
5. **Parsing** — read the score lines inside `<answer> … </answer>`; each aspect is a float in
   `[0,1]` or `NA`. **Quality = equal-mean of the non-`NA` aspects.** For pairwise, the higher
   mean wins (ties / parse-failures are dropped)."""


def block(title, text):
    return f"### {title}\n\n```text\n{text}\n```\n"


def write(path, header, intro, system, prompts, usage):
    parts = [f"# {header}\n", intro, "", "### System prompt (shared)\n", f"```text\n{system}\n```\n"]
    for t, p in prompts:
        parts.append(block(t, p))
    parts.append(usage)
    parts.append("\n> Auto-generated from `codecarena/prompts/pairwise_aspect_think.py` by "
                 "`docs/prompts/build_prompt_docs.py` — do not edit by hand; edit the source and rerun.\n")
    open(path, "w").write("\n".join(parts))
    print("wrote", path)


write(
    os.path.join(OUT, "image.md"),
    "CodecArena — IMAGE prompts (single still frame)",
    "For **image-coding** quality assessment: each stimulus is a **single still frame** (one image "
    "placeholder per stimulus). `TEMPORAL` is **not assessable on a still and is always `NA`**.",
    SYSTEM_PROMPT,
    [("Single-reconstruction scoring (REFERENCE + RECONSTRUCTION → 5 lines)", SINGLE_ASPECT_IMAGE_THINK_PROMPT),
     ("Pairwise A/B comparison (REFERENCE + A + B → 10 lines)", ASPECT_PROMPT_IMAGE_THINK)],
    USAGE_COMMON,
)

write(
    os.path.join(OUT, "video.md"),
    "CodecArena — VIDEO prompts (K-frame filmstrip)",
    "For **video** quality assessment: each stimulus is a **filmstrip of K frames sampled uniformly "
    "from the clip** (K image placeholders per stimulus, e.g. K=7; left=earliest, right=latest). "
    "`TEMPORAL` (cross-frame stability) **is** scored here.",
    SYSTEM_PROMPT,
    [("Single-reconstruction scoring (REFERENCE + RECONSTRUCTION → 5 lines)", SINGLE_ASPECT_THINK_PROMPT),
     ("Pairwise A/B comparison (REFERENCE + A + B → 10 lines)", ASPECT_PROMPT_THINK)],
    USAGE_COMMON,
)
