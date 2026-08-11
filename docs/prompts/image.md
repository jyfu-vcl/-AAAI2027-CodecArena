# CodecArena — IMAGE prompts (single still frame)

For **image-coding** quality assessment: each stimulus is a **single still frame** (one image placeholder per stimulus). `TEMPORAL` is **not assessable on a still and is always `NA`**.

### System prompt (shared)

```text
A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>
```

### Single-reconstruction scoring (REFERENCE + RECONSTRUCTION → 5 lines)

```text
You are shown TWO images, in order: REFERENCE and RECONSTRUCTION
(a codec reconstruction of the REFERENCE, a single still frame). Score how well the
RECONSTRUCTION preserves the REFERENCE's CORRECT, RECOGNIZABLE information on the aspects
below, each in [0,1]. Output NA for an aspect ABSENT from the reference. Neither
unrecognizable blur/collapse NOR hallucinated/wrong content earns credit; faithful content
(crisp OR honestly soft but still correct) scores high.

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

Put your per-aspect reasoning (IDENTITY, OBJECTS, TEXT, TEXTURE; grounded in concrete
reference evidence) inside <think> </think>. Then inside <answer> </answer> give your
final scores as EXACTLY these 5 lines (TEMPORAL must be NA):
IDENTITY: <0-1|NA>
OBJECTS: <0-1|NA>
TEXT: <0-1|NA>
TEXTURE: <0-1|NA>
TEMPORAL: NA
```

### Pairwise A/B comparison (REFERENCE + A + B → 10 lines)

```text
You are shown THREE images, in order: REFERENCE, Reconstruction A,
Reconstruction B. A and B are codec reconstructions of the REFERENCE (a single still frame).

Score EACH reconstruction (A and B) INDEPENDENTLY on the aspects below, each in [0,1].
Output NA for an aspect ABSENT from the reference. Judge faithfulness: neither
unrecognizable blur/collapse NOR hallucinated/wrong content earns credit; faithful content
(crisp OR honestly soft but still correct) scores high.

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

Put your per-aspect reasoning for BOTH A and B (IDENTITY, OBJECTS, TEXT, TEXTURE; grounded
in concrete reference evidence) inside <think> </think>. Then inside <answer> </answer>
give your final scores as EXACTLY these 10 lines (TEMPORAL must be NA):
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
```

## How to use

1. **System prompt** — put `SYSTEM_PROMPT` (the R1 think/answer convention) as the `system` turn.
2. **User turn** — image placeholders **in order**, then the task prompt text:
   - *Single-reconstruction scoring*: `REFERENCE` then `RECONSTRUCTION`.
   - *Pairwise A/B*: `REFERENCE`, then `Reconstruction A`, then `Reconstruction B`.
3. **Opening `<think>` (family-specific):**
   - **Qwen3-VL-8B-Instruct** does **not** open `<think>` on its own — **prefill `"<think>\n"`**
     onto the assistant generation prompt (append it after `<|im_start|>assistant\n`).
   - **Qwen2.5-VL-7B-Instruct** self-opens `<think>` from the system prompt — **no prefill**.
4. **Decoding** — greedy, `max_new_tokens=1024` (room for the `<think>` trace + score lines).
5. **Parsing** — read the score lines inside `<answer> … </answer>`; each aspect is a float in
   `[0,1]` or `NA`. **Quality = equal-mean of the non-`NA` aspects.** For pairwise, the higher
   mean wins (ties / parse-failures are dropped).

> Auto-generated from `codecarena/prompts/pairwise_aspect_think.py` by `docs/prompts/build_prompt_docs.py` — do not edit by hand; edit the source and rerun.
