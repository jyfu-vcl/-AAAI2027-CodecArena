# CodecArena — VIDEO prompts (K-frame filmstrip)

For **video** quality assessment: each stimulus is a **filmstrip of K frames sampled uniformly from the clip** (K image placeholders per stimulus, e.g. K=7; left=earliest, right=latest). `TEMPORAL` (cross-frame stability) **is** scored here.

### System prompt (shared)

```text
A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>
```

### Single-reconstruction scoring (REFERENCE + RECONSTRUCTION → 5 lines)

```text
You are shown TWO filmstrip images, in order: REFERENCE and RECONSTRUCTION
(a codec reconstruction of the REFERENCE). Each filmstrip is a row of frames sampled
uniformly from a short video. Score how well the RECONSTRUCTION preserves the
REFERENCE's CORRECT, RECOGNIZABLE information on 5 aspects, each in [0,1]. Output NA for
an aspect ABSENT from the reference (no readable text -> TEXT NA; no people/animal faces
-> IDENTITY NA). Neither unrecognizable blur/collapse NOR hallucinated/wrong content
earns credit; faithful content (crisp OR honestly soft but still correct) scores high.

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

Put your per-aspect reasoning (grounded in concrete reference evidence: which face, which
object, what changed) inside <think> </think>. Then inside <answer> </answer> give your
final scores as EXACTLY these 5 lines and nothing else:
IDENTITY: <0-1|NA>
OBJECTS: <0-1|NA>
TEXT: <0-1|NA>
TEXTURE: <0-1|NA>
TEMPORAL: <0-1|NA>
```

### Pairwise A/B comparison (REFERENCE + A + B → 10 lines)

```text
You are shown THREE filmstrip images, in order: REFERENCE, Reconstruction A,
Reconstruction B. A and B are codec reconstructions of the REFERENCE. Each filmstrip
is a row of frames sampled uniformly from a short video (left=earliest, right=latest).

Score EACH reconstruction (A and B) INDEPENDENTLY on 5 aspects, each in [0,1]. Output NA
for an aspect ABSENT from the reference. Judge faithfulness: neither unrecognizable
blur/collapse NOR hallucinated/wrong content earns credit; faithful content (crisp OR
honestly soft but still correct) scores high. Do NOT let one aspect stand in for another.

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

Put your per-aspect reasoning for BOTH A and B (grounded in concrete reference evidence:
which face, which object, what changed) inside <think> </think>. Then inside <answer>
</answer> give your final scores as EXACTLY these 10 lines and nothing else:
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
