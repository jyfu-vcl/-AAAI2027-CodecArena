# CodecArena prompts

The exact prompts the CodecArena judges are trained and evaluated with. Two modalities,
each with a single-reconstruction (scoring) form and a pairwise (A-vs-B) form:

| File | Modality | Stimulus | `TEMPORAL` |
|---|---|---|---|
| [`image.md`](image.md) | image-coding | one **still frame** per stimulus | always `NA` |
| [`video.md`](video.md) | video | a **K-frame filmstrip** per stimulus (e.g. K=7) | scored |

Both share one R1 `<think>…</think><answer>…</answer>` system prompt. Each file lists the full
system + task prompt text and a **"How to use"** section (message assembly, the family-specific
`<think>` opening — prefill for Qwen3-VL-Instruct, none for Qwen2.5-VL — decoding, and parsing:
quality = equal-mean of the non-`NA` aspect scores).

The docs are generated **verbatim** from the source of truth
`codecarena/prompts/pairwise_aspect_think.py`:

```bash
python docs/prompts/build_prompt_docs.py   # regenerate image.md / video.md after editing the source
```
