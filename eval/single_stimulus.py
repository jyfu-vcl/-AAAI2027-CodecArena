"""Single-stimulus evaluation against CodecArena-Bench."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from codecarena.parsing_aspect import parse_single_aspect
from codecarena.prompts.pairwise_aspect import SINGLE_ASPECT_PROMPT
from codecarena.prompts.pairwise_aspect_think import SYSTEM_PROMPT, SINGLE_ASPECT_THINK_PROMPT
from codecarena.prompts.pairwise_fr import _sample_frames
from codecarena.train_grpo import _inject_assistant_prefill
from eval.common import (
    RESOLUTIONS,
    load_benchmark,
    load_consensus,
    project_path,
    ranking_metrics,
    read_json,
    selected_resolutions,
    validate_tag,
    write_json,
)

DEFAULT_BENCHMARK = "data/CodecArena-Bench"
DEFAULT_CONSENSUS = "data/CodecArena-Bench/consensus_rankings.json"
DEFAULT_CHECKPOINT = "models/CodecArena"
DEFAULT_PROCESSOR = "models/Qwen3-VL-8B-Instruct"
DEFAULT_OUTPUT = "outputs/eval/single_stimulus"


def cache_path(output: Path, tag: str, frames: int, shards: int, shard: int) -> Path:
    suffix = "" if shards == 1 else f".shard{shard}of{shards}"
    return output / f"{tag}_k{frames}{suffix}.json"


def build_inputs(processor, model, ref: str, recon: str, frames: int, plain: bool):
    body = (
        [{"type": "text", "text": f"REFERENCE ({frames} frames):"}]
        + [{"type": "image"}] * frames
        + [{"type": "text", "text": f"RECONSTRUCTION ({frames} frames):"}]
        + [{"type": "image"}] * frames
    )
    if plain:
        messages = [{"role": "user", "content": body + [{"type": "text", "text": SINGLE_ASPECT_PROMPT}]}]
    else:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": body + [{"type": "text", "text": SINGLE_ASPECT_THINK_PROMPT}]},
        ]
    images = _sample_frames(ref, frames) + _sample_frames(recon, frames)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=images, return_tensors="pt").to(model.device)


def infer(args, groups: list[dict]) -> None:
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

    cases = [(group, member) for group in groups for member in group["members"]]
    cases = [case for index, case in enumerate(cases) if index % args.shards == args.shard]
    print(f"[{args.tag} shard {args.shard}/{args.shards}] {len(cases)} single-stimulus cases", flush=True)
    for index, (group, member) in enumerate(cases, 1):
        key = f"{group['group_id']}::{member['idx']}"
        if key in cache and not cache[key].get("parse_failed", True):
            continue
        inputs = build_inputs(
            processor, model, group["ref_path"], member["recon_path"], args.frames, args.plain
        )
        with torch.no_grad():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
        raw = processor.batch_decode(
            generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0]
        scores, total, failed = parse_single_aspect(raw)
        cache[key] = {
            "group_id": group["group_id"],
            "resolution": group["resolution"],
            "idx": member["idx"],
            "label": member["label"],
            "scores": scores,
            "total": total,
            "parse_failed": failed,
            "raw": raw,
        }
        if index % 10 == 0 or index == len(cases):
            write_json(path, cache)
            print(f"  {index}/{len(cases)} {key} total={total} failed={failed}", flush=True)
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
    print(f"merged {len(merged)} cases into {target}")


def evaluate(args, groups: list[dict], consensus: dict) -> None:
    output = project_path(args.output)
    generations = read_json(cache_path(output, args.tag, args.frames, 1, 0))
    splits = {"overall": groups}
    splits.update({resolution: [g for g in groups if g["resolution"] == resolution] for resolution in RESOLUTIONS})
    summary = {name: ranking_metrics(rows, consensus, generations) for name, rows in splits.items() if rows}
    print(f"single-stimulus ranking vs human consensus: {args.tag}, k={args.frames}")
    print(f"{'split':<10}{'SRCC':>10}{'PLCC':>10}{'pool-S':>10}{'pool-P':>10}{'groups':>9}{'missing':>10}")
    for name, metrics in summary.items():
        print(
            f"{name:<10}{metrics['mean_srcc']:>10.3f}{metrics['mean_plcc']:>10.3f}"
            f"{metrics['pooled_srcc']:>10.3f}{metrics['pooled_plcc']:>10.3f}"
            f"{metrics['groups']:>9}{metrics['missing_or_failed']:>10}"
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
    parser.add_argument("--plain", action="store_true", help="use the direct-answer prompt")
    parser.add_argument("--prefill", default="<think>\n")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    args.tag = validate_tag(args.tag)
    if args.frames < 1 or args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("frames/shards must be positive and shard must be in [0, shards)")
    return args


def main() -> None:
    args = parse_args()
    if args.phase == "merge":
        merge(args)
        return
    consensus = load_consensus(args.consensus)
    resolutions = selected_resolutions(args.resolutions, args.frames)
    groups = load_benchmark(args.benchmark, consensus, resolutions)
    if args.phase == "infer":
        infer(args, groups)
    else:
        evaluate(args, groups, consensus)


if __name__ == "__main__":
    main()
