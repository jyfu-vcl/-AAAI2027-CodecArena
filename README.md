<a id="readme-top"></a>

<div align="center">

<h1>[AAAI 2027🔥] CodecArena: Codec Quality Assessment <br> via Visual Reinforcement Learning</h3>

<p>
Jiaye Fu<sup>1,2,*</sup>, Weiqi Li<sup>1,3,*</sup>, Yanchen Zhao<sup>2</sup>, Qiankun Gao<sup>1</sup>,<br>
Xiandong Meng<sup>3</sup>, Jian Zhang<sup>1</sup>, Siwei Ma<sup>2</sup>, Jiaqi Zhang<sup>2,†</sup>
</p>

<p>
<sup>1</sup> School of Electronic and Computer Engineering, Peking University<br>
<sup>2</sup> School of Computer Science, Peking University<br>
<sup>3</sup> Pengcheng Laboratory
</p>

<p>
<sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author
</p>

<p>
🏠 <a href="https://jyfu-vcl.github.io/codecarena/">Project Page</a> &nbsp; | &nbsp;
📄 <a href="https://arxiv.org/abs/2608.09139">Paper</a> &nbsp; | &nbsp;
🤗 Model Weights: Not Released Yet &nbsp; | &nbsp;
🗂️ Training Data: Not Released Yet &nbsp; | &nbsp;
🏆 Benchmark: Not Released Yet
</p>

</div>

---

## Table of Contents

- [Introduction](#introduction)
- [Highlights](#highlights)
- [Resources](#resources)
- [TODO List](#todo-list)
- [Quick Start](#quick-start)
  - [Installation](#installation)
  - [Prepare Assets](#prepare-assets)
  - [Training](#training)
  - [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Citation](#citation)

## Introduction

**CodecArena** is a source-conditioned vision-language judge for codec quality
assessment. Given a reference and its reconstruction candidates, it reasons
about five fidelity facets—**identity, objects, text, texture, and temporal
consistency**—and produces an interpretable quality judgment aligned with human
preference.

The model is optimized with **Facet-GRPO**, which combines holistic pairwise
preference learning with facet-level weak anchors. This repository provides the
training code, judge prompts, and public evaluation protocols.

## Highlights

- **Fidelity-aware assessment:** detects semantic and identity errors that can
  be missed by feature- or texture-similarity metrics.
- **Facet-grounded reinforcement learning:** aligns pairwise preferences while
  keeping each verdict attributable to five quality facets.
- **Image and video support:** variable-frame training unifies still-image and
  multi-frame inputs in one judge.
- **Reproducible evaluation:** provides focused single-stimulus and pairwise
  protocols on CodecArena-Bench.

## Resources

| Resource | Description | Link |
|---|---|---|
| Paper | Method and experimental results | [arXiv:2608.09139](https://arxiv.org/abs/2608.09139) |
| Project Page | Overview and release updates | [CodecArena](https://jyfu-vcl.github.io/codecarena/) |
| Model Weights | CodecArena checkpoint | **Not Released Yet** |
| CodecArena-1K | Automatic preference data with 1,500 comparison groups | **Not Released Yet** |
| CodecArena-Bench | Human-ranked, source-disjoint benchmark | **Not Released Yet** |
| Judge Prompts | Image and video evaluation prompts | [Documentation](docs/prompts/) |

## TODO List

All unreleased resources below will be made publicly available.

- [x] Release the paper and project page.
- [ ] Release the CodecArena model weights.
- [ ] Release the CodecArena-1K training data.
- [ ] Release CodecArena-Bench and its human rankings.

## Quick Start

### Installation

CodecArena requires Python 3.10 or later.

```bash
git clone https://github.com/jyfu-vcl/CodecArena.git
cd CodecArena
pip install -e '.[eval]'
```

For the provided DeepSpeed training recipes, install the additional dependency:

```bash
pip install -e '.[eval,gpu8]'
```

### Prepare Assets

After the assets are released, place them under the repository root or override
the corresponding paths in the config/CLI:

```text
models/
├── CodecArena/
├── Qwen3-VL-8B-Instruct/
└── Qwen2.5-VL-7B-Instruct/
data/
├── CodecArena-Bench/
└── auto-label-data-1000/
```

The evaluation defaults expect the human consensus file at
`data/CodecArena-Bench/consensus_rankings.json`.

### Training

Two public eight-GPU recipes are provided:

| Base model | Configuration |
|---|---|
| Qwen3-VL-8B-Instruct | `configs/qwen3_vl_8b.yaml` |
| Qwen2.5-VL-7B-Instruct | `configs/qwen25_vl_7b.yaml` |

Launch either recipe with the shared training script:

```bash
bash scripts/run_grpo.sh configs/qwen3_vl_8b.yaml
```

The training flow is:

1. Load source-disjoint comparison groups and sample within-group pairs.
2. Build reference-conditioned image/video prompts.
3. Generate facet scores and optimize the configured GRPO rewards.
4. Save checkpoints and logs under `outputs/`.

### Evaluation

Both public protocols follow `infer → evaluate`. When inference is sharded, run
`merge` between these two stages.

```bash
# Single-stimulus: score each reconstruction independently.
python -m eval.single_stimulus infer --tag codecarena --frames 7
python -m eval.single_stimulus evaluate --tag codecarena --frames 7

# Pairwise: compare two reconstructions against the same reference.
python -m eval.pairwise infer --tag codecarena --frames 7
python -m eval.pairwise evaluate --tag codecarena --frames 7
```

For distributed inference, add `--shards N --shard I` to each `infer` process,
then run the matching `merge --shards N` command once. Use `--checkpoint`,
`--processor`, `--benchmark`, `--consensus`, and `--output` to override the
relative defaults.

## Project Structure

| Path | Purpose |
|---|---|
| `codecarena/` | Tasks, prompts, rewards, parsers, data loading, and GRPO training |
| `configs/` | One Qwen3-VL recipe, one Qwen2.5-VL recipe, and shared runtime configs |
| `scripts/` | Shared eight-GPU training launcher |
| `eval/` | Single-stimulus and pairwise public evaluation |
| `docs/prompts/` | Exact image and video judge prompts |

## Citation

If you find CodecArena useful, please cite:

```bibtex
@article{fu2026codecarena,
  title   = {CodecArena: Codec Quality Assessment via Visual Reinforcement Learning},
  author  = {Fu, Jiaye and Li, Weiqi and Zhao, Yanchen and Gao, Qiankun and Meng, Xiandong and Zhang, Jian and Ma, Siwei and Zhang, Jiaqi},
  journal = {arXiv preprint arXiv:2608.09139},
  year    = {2026}
}
```

<p align="right"><a href="#readme-top">Back to top ↑</a></p>
