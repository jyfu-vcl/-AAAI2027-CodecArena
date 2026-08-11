"""Shared helpers for the public single-stimulus and pairwise evaluations."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESOLUTIONS = ("256p", "480p", "720p", "1080p")
ALL_RESOLUTIONS = frozenset(RESOLUTIONS)
LONG_VIDEO_RESOLUTIONS = frozenset(("480p", "720p", "1080p"))


def project_path(value: str | Path) -> Path:
    """Resolve a user-supplied path; relative paths are anchored at the repo root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_tag(tag: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        raise ValueError("tag may contain only letters, digits, dot, underscore, and dash")
    return tag


def selected_resolutions(value: str, frames: int) -> set[str]:
    if value:
        tiers = {item.strip() for item in value.split(",") if item.strip()}
        unknown = tiers - ALL_RESOLUTIONS
        if unknown:
            raise ValueError(f"unknown resolutions: {sorted(unknown)}")
        return tiers
    return set(LONG_VIDEO_RESOLUTIONS if frames > 7 else ALL_RESOLUTIONS)


def load_consensus(path: str | Path) -> dict[tuple[str, str], dict]:
    raw = read_json(project_path(path))
    rows = raw.values() if isinstance(raw, dict) else raw
    return {(row["tier"], row["source_id"]): row for row in rows}


def _member_filename(label: str) -> str:
    return label.replace("__", "_") + ".mp4"


def _tier_rows(benchmark: Path, resolution: str) -> dict[str, dict]:
    path = benchmark / "labels" / resolution / "results" / f"tiers_{resolution}_fused.json"
    if not path.exists():
        return {}
    raw = read_json(path)
    rows = raw.values() if isinstance(raw, dict) else raw
    return {row["source_id"]: row for row in rows}


def load_benchmark(
    benchmark_path: str | Path,
    consensus: dict[tuple[str, str], dict],
    resolutions: set[str],
) -> list[dict]:
    """Load the public benchmark layout and retain human-labelled groups only."""
    benchmark = project_path(benchmark_path)
    index_path = benchmark / "INDEX.json"
    if not index_path.exists():
        raise FileNotFoundError(
            f"benchmark index not found: {index_path}. "
            "Place CodecArena-Bench under data/ or pass --benchmark."
        )

    tiers = {resolution: _tier_rows(benchmark, resolution) for resolution in resolutions}
    groups = []
    for entry in read_json(index_path):
        resolution = entry["tier"]
        source_id = entry["source_id"]
        human = consensus.get((resolution, source_id))
        if resolution not in resolutions or human is None:
            continue

        clip_dir = benchmark / resolution / source_id
        label_path = clip_dir / "labels.json"
        if label_path.exists():
            labels = read_json(label_path)
        else:
            labels = tiers.get(resolution, {}).get(source_id)
        if labels is None:
            raise FileNotFoundError(f"labels not found for {resolution}/{source_id}")

        members = []
        for member in labels["members"]:
            members.append(
                {
                    "idx": member["idx"],
                    "label": member["label"],
                    "recon_path": str(clip_dir / _member_filename(member["label"])),
                }
            )
        members.sort(key=lambda item: item["idx"])
        groups.append(
            {
                "group_id": f"{resolution}_{source_id}",
                "resolution": resolution,
                "source_id": source_id,
                "category": labels.get("category", entry.get("category", "unknown")),
                "ref_path": str(clip_dir / "original.mp4"),
                "members": members,
            }
        )
    groups.sort(key=lambda group: (RESOLUTIONS.index(group["resolution"]), group["source_id"]))
    return groups


def correlation(prediction: list[float], target: list[float]) -> tuple[float | None, float | None]:
    """Return (PLCC, SRCC), or (None, None) for a degenerate group."""
    if len(prediction) < 3 or len(set(prediction)) < 2 or len(set(target)) < 2:
        return None, None
    from scipy.stats import pearsonr, spearmanr

    plcc = float(pearsonr(prediction, target)[0])
    srcc = float(spearmanr(prediction, target).correlation)
    if math.isnan(plcc) or math.isnan(srcc):
        return None, None
    return plcc, srcc


def ranking_metrics(groups: list[dict], consensus: dict, generations: dict) -> dict:
    """Compute mean-group and pooled correlations against negative human mean rank."""
    per_srcc, per_plcc, pooled_pred, pooled_human = [], [], [], []
    missing = 0
    for group in groups:
        human = consensus[(group["resolution"], group["source_id"])]
        human_score = {member["label"]: -float(member["mean_rank"]) for member in human["members"]}
        prediction, target = [], []
        for member in group["members"]:
            record = generations.get(f"{group['group_id']}::{member['idx']}")
            score = None if not record or record.get("parse_failed") else record.get("total")
            if score is None or member["label"] not in human_score:
                missing += 1
                continue
            prediction.append(float(score))
            target.append(human_score[member["label"]])
        plcc, srcc = correlation(prediction, target)
        if plcc is not None:
            per_plcc.append(plcc)
            per_srcc.append(srcc)
            pooled_pred.extend(prediction)
            pooled_human.extend(target)

    pooled_plcc, pooled_srcc = correlation(pooled_pred, pooled_human)
    mean = lambda values: sum(values) / len(values) if values else float("nan")
    return {
        "mean_srcc": mean(per_srcc),
        "mean_plcc": mean(per_plcc),
        "pooled_srcc": pooled_srcc if pooled_srcc is not None else float("nan"),
        "pooled_plcc": pooled_plcc if pooled_plcc is not None else float("nan"),
        "groups": len(per_srcc),
        "missing_or_failed": missing,
    }
