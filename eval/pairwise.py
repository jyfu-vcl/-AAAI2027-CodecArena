"""Pairwise evaluation against CodecArena-Bench."""

from __future__ import annotations

import argparse
import glob
import itertools
import random
from pathlib import Path

from codecarena.parsing_aspect import parse_aspect_verdict
from codecarena.prompts.pairwise_aspect import build_pairwise_aspect_frames
from codecarena.prompts.pairwise_aspect_think import build_pairwise_aspect_frames_think
from codecarena.prompts.pairwise_fr import _sample_frames
from codecarena.train_grpo import _inject_assistant_prefill
from eval.common import (
    load_benchmark,
    load_consensus,
    project_path,
    read_json,
    selected_resolutions,
    validate_tag,
    write_json,
)

DEFAULT_BENCHMARK = "data/CodecArena-Bench"
DEFAULT_CONSENSUS = "data/CodecArena-Bench/consensus_rankings.json"
DEFAULT_CHECKPOINT = "models/CodecArena"
DEFAULT_PROCESSOR = "models/Qwen3-VL-8B-Instruct"
DEFAULT_OUTPUT = "outputs/eval/pairwise"


def cache_path(output: Path, tag: str, frames: int, shards: int, shard: int) -> Path:
    suffix = "" if shards == 1 else f".shard{shard}of{shards}"
    return output / f"{tag}_k{frames}{suffix}.json"


def sample_pairs(groups: list[dict], consensus: dict, pairs_per_group: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pairs = []
    for group in groups:
        human = consensus[(group["resolution"], group["source_id"])]
        mean_rank = {member["label"]: float(member["mean_rank"]) for member in human["members"]}
        recon = {member["label"]: member["recon_path"] for member in group["members"]}
        candidates = list(itertools.combinations(sorted(mean_rank.keys() & recon.keys()), 2))
        rng.shuffle(candidates)
        kept = 0
        for left, right in candidates:
            if kept >= pairs_per_group:
                break
            if mean_rank[left] == mean_rank[right]:
                continue
            a_label, b_label = (left, right) if rng.random() < 0.5 else (right, left)
            pairs.append(
                {
                    "group_id": group["group_id"],
                    "resolution": group["resolution"],
                    "ref_path": group["ref_path"],
                    "a_label": a_label,
                    "a_path": recon[a_label],
                    "b_label": b_label,
                    "b_path": recon[b_label],
                    "human_winner": "A" if mean_rank[a_label] < mean_rank[b_label] else "B",
                    "rank_margin": abs(mean_rank[a_label] - mean_rank[b_label]),
                }
            )
            kept += 1
    return pairs


def infer(args, pairs: list[dict]) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    path = cache_path(output, args.tag, args.frames, args.shards, args.shard)
    cache = read_json(path) if path.exists() else {}

    processor = AutoProcessor.from_pretrained(str(project_path(args.processor)), trust_remote_code=True)
    if args.prefill and not args.plain:
        _inject_assistant_prefill(processor, args.prefill)
    model = AutoModelForImageTextToText.from_pretrained(
        str(project_path(args.checkpoint)), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    builder = build_pairwise_aspect_frames if args.plain else build_pairwise_aspect_frames_think
    messages = builder({}, num_frames=args.frames)
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    shard_pairs = pairs[args.shard :: args.shards]
    print(f"[{args.tag} shard {args.shard}/{args.shards}] {len(shard_pairs)} pairwise cases", flush=True)
    for index, pair in enumerate(shard_pairs, 1):
        key = f"{pair['group_id']}::{pair['a_label']}__vs__{pair['b_label']}"
        if key in cache and not cache[key].get("parse_failed", True):
            continue
        images = (
            _sample_frames(pair["ref_path"], args.frames)
            + _sample_frames(pair["a_path"], args.frames)
            + _sample_frames(pair["b_path"], args.frames)
        )
        inputs = processor(text=[prompt], images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
        raw = processor.batch_decode(
            generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0]
        verdict = parse_aspect_verdict(raw)
        cache[key] = {
            "group_id": pair["group_id"],
            "resolution": pair["resolution"],
            "a_label": pair["a_label"],
            "b_label": pair["b_label"],
            "human_winner": pair["human_winner"],
            "rank_margin": pair["rank_margin"],
            "avg_a": verdict.avg_a,
            "avg_b": verdict.avg_b,
            "model_winner": verdict.winner,
            "parse_failed": verdict.parse_failed,
            "raw": raw,
        }
        if index % 10 == 0 or index == len(shard_pairs):
            write_json(path, cache)
            print(
                f"  {index}/{len(shard_pairs)} {key} "
                f"model={verdict.winner} human={pair['human_winner']}",
                flush=True,
            )
    write_json(path, cache)
    print(f"wrote {path}")


def merge(args) -> None:
    output = project_path(args.output)
    merged = {}
    pattern = output / f"{args.tag}_k{args.frames}.shard*of{args.shards}.json"
    for path_string in sorted(glob.glob(str(pattern))):
        for key, value in read_json(path_string).items():
            if key not in merged or not value.get("parse_failed", True):
                merged[key] = value
    target = cache_path(output, args.tag, args.frames, 1, 0)
    write_json(target, merged)
    print(f"merged {len(merged)} pairs into {target}")


def _accuracy(rows: list[dict]) -> dict:
    parsed = [row for row in rows if not row.get("parse_failed") and row.get("model_winner") in ("A", "B")]
    correct = sum(row["model_winner"] == row["human_winner"] for row in parsed)
    return {
        "accuracy": correct / len(parsed) if parsed else float("nan"),
        "correct": correct,
        "scored": len(parsed),
        "missing_or_failed": len(rows) - len(parsed),
    }


def evaluate(args) -> None:
    output = project_path(args.output)
    rows = list(read_json(cache_path(output, args.tag, args.frames, 1, 0)).values())
    splits = {"overall": rows}
    splits.update({resolution: [row for row in rows if row["resolution"] == resolution] for resolution in sorted({r["resolution"] for r in rows})})
    splits.update(
        {
            "margin_lt_1": [row for row in rows if row["rank_margin"] < 1],
            "margin_1_to_2": [row for row in rows if 1 <= row["rank_margin"] < 2],
            "margin_ge_2": [row for row in rows if row["rank_margin"] >= 2],
        }
    )
    summary = {name: _accuracy(subset) for name, subset in splits.items() if subset}
    print(f"pairwise A/B accuracy vs human consensus: {args.tag}, k={args.frames}")
    print(f"{'split':<16}{'accuracy':>11}{'correct':>10}{'scored':>9}{'missing':>10}")
    for name, metrics in summary.items():
        print(
            f"{name:<16}{metrics['accuracy']:>11.3f}{metrics['correct']:>10}"
            f"{metrics['scored']:>9}{metrics['missing_or_failed']:>10}"
        )
    target = output / f"{args.tag}_k{args.frames}_metrics.json"
    write_json(target, summary)
    print(f"wrote {target}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("infer", "merge", "evaluate"))
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    parser.add_argument("--consensus", default=DEFAULT_CONSENSUS)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--processor", default=DEFAULT_PROCESSOR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tag", default="codecarena")
    parser.add_argument("--frames", type=int, default=7)
    parser.add_argument("--resolutions", default="", help="comma-separated; inferred from --frames by default")
    parser.add_argument("--pairs-per-group", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--plain", action="store_true", help="use the direct-answer pairwise prompt")
    parser.add_argument("--prefill", default="<think>\n")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    args.tag = validate_tag(args.tag)
    if args.frames < 1 or args.pairs_per_group < 1 or args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("frames/pairs/shards must be positive and shard must be in [0, shards)")
    return args


def main() -> None:
    args = parse_args()
    if args.phase == "merge":
        merge(args)
        return
    if args.phase == "evaluate":
        evaluate(args)
        return
    consensus = load_consensus(args.consensus)
    resolutions = selected_resolutions(args.resolutions, args.frames)
    groups = load_benchmark(args.benchmark, consensus, resolutions)
    pairs = sample_pairs(groups, consensus, args.pairs_per_group, args.seed)
    infer(args, pairs)


if __name__ == "__main__":
    main()
