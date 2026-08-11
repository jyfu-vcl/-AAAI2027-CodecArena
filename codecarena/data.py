"""Load pairwise records and create source-disjoint splits."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Iterable

CATEGORIES = ("face", "general", "motion", "texture")


@dataclass
class DataConfig:
    data_root: str
    groups_file: str
    tiers_file: str
    val_groups: int = 50
    val_ids_file: str = ""
    pairs_per_group: int = 28
    seed: int = 0
    task: str = "pairwise_bt"


@dataclass
class Member:
    basename: str
    bt: float
    gt: float = 0.0
    asp: list = field(default_factory=list)
    recon_path: str = ""


@dataclass
class Group:
    group_id: str
    category: str
    members: list[Member] = field(default_factory=list)


def _basename_from_path(p: str) -> str:
    return os.path.basename(p)


def _resolve(data_root: str, p: str) -> str:
    """Resolve a stored member path under ``data_root``."""
    path = Path(p)
    for index, part in enumerate(path.parts):
        if part.startswith("dataset_"):
            return str(Path(data_root).joinpath(*path.parts[index:]))
    if path.is_absolute():
        raise ValueError(f"absolute member path has no dataset_* segment: {p}")
    return str(Path(data_root) / path)


_METRIC6 = [("vlm_score", True), ("dists", False), ("lpips", False),
            ("musiq", True), ("clipiqa", True), ("face_id", True)]
_ASPECTS = ["identity", "objects", "text", "texture", "temporal"]


def _norm(vals, higher_better):
    """Within-group min-max to [0,1] over present values; None stays None."""
    present = [v for v in vals if v is not None]
    if len(present) < 2 or max(present) == min(present):
        return [None if v is None else 0.5 for v in vals]
    lo, hi = min(present), max(present)
    out = []
    for v in vals:
        if v is None:
            out.append(None)
        else:
            x = (v - lo) / (hi - lo)
            out.append(x if higher_better else 1.0 - x)
    return out


def load_groups(cfg: DataConfig) -> list[Group]:
    """Join the groups (paths) and tiers (scores) files into Group objects."""
    with open(cfg.groups_file) as f:
        groups_raw = json.load(f)
    with open(cfg.tiers_file) as f:
        tiers_raw = json.load(f)

    paths_by_gid: dict[str, dict[int, str]] = {}
    for g in groups_raw:
        paths_by_gid[g["group_id"]] = {m["idx"]: m["path"] for m in g["members"]}

    groups: list[Group] = []
    for g in tiers_raw:
        gid = g["group_id"]
        idx_to_path = paths_by_gid.get(gid, {})
        raw = g["members"]
        normed = {src: _norm([m.get(src) for m in raw], hib) for src, hib in _METRIC6}
        members = []
        for j, m in enumerate(raw):
            path = idx_to_path.get(m["idx"], m.get("path", ""))
            present = [normed[src][j] for src, _ in _METRIC6 if normed[src][j] is not None]
            gt = sum(present) / len(present) if present else 0.0
            asc = m.get("aspect_scores") or {}
            asp = [(-1.0 if asc.get(k) is None else float(asc.get(k))) for k in _ASPECTS]
            members.append(
                Member(
                    basename=_basename_from_path(path),
                    bt=float(m["bt_score"]),
                    gt=gt,
                    asp=asp,
                    recon_path=_resolve(cfg.data_root, path),
                )
            )
        groups.append(Group(group_id=gid, category=g["category"], members=members))
    return groups


def rec_path(cfg: DataConfig, member: Member) -> str:
    """Return the reconstruction path."""
    return member.recon_path


def ref_path(cfg: DataConfig, group: Group, member: Member) -> str:
    """Return the matching reference path."""
    path = Path(member.recon_path)
    try:
        recon_index = path.parts.index("reconstructed")
    except ValueError as exc:
        raise ValueError(f"reconstruction path has no reconstructed segment: {path}") from exc
    dataset_root = Path(*path.parts[:recon_index])
    return str(dataset_root / "source" / group.category / member.basename)


def split_groups(groups: list[Group], cfg: DataConfig) -> tuple[list[Group], list[Group]]:
    """Create source-disjoint training and validation groups."""
    if cfg.val_ids_file:
        with open(cfg.val_ids_file) as f:
            val_ids = set(json.load(f))
        present = {g.group_id for g in groups}
        missing = val_ids - present
        if missing:
            raise ValueError(f"val_ids_file lists {len(missing)} group_ids not in the data, "
                             f"e.g. {sorted(missing)[:5]}")
        val = [g for g in groups if g.group_id in val_ids]
        train = [g for g in groups if g.group_id not in val_ids]
        return train, val

    rng = random.Random(cfg.seed)
    n_cat = len(CATEGORIES)
    base = cfg.val_groups // n_cat
    rem = cfg.val_groups % n_cat
    train: list[Group] = []
    val: list[Group] = []
    for i, cat in enumerate(CATEGORIES):
        k = base + (1 if i < rem else 0)
        cat_groups = [g for g in groups if g.category == cat]
        rng.shuffle(cat_groups)
        val.extend(cat_groups[:k])
        train.extend(cat_groups[k:])
    return train, val


def _make_pairs(group: Group, cfg: DataConfig, rng: random.Random) -> list[dict]:
    """Sample within-group member pairs as flat records (A/B order randomized)."""
    all_pairs = list(combinations(group.members, 2))
    rng.shuffle(all_pairs)
    all_pairs = all_pairs[: cfg.pairs_per_group]

    records = []
    for m1, m2 in all_pairs:
        if rng.random() < 0.5:
            a, b = m1, m2
        else:
            a, b = m2, m1
        records.append(
            {
                "task": cfg.task,
                "ref_path": ref_path(cfg, group, a),
                "a_path": rec_path(cfg, a),
                "b_path": rec_path(cfg, b),
                "bt_a": a.bt,
                "bt_b": b.bt,
                "gt_a": a.gt,
                "gt_b": b.gt,
                "aspect_a": a.asp,
                "aspect_b": b.asp,
            }
        )
    return records


def build_records(groups: Iterable[Group], cfg: DataConfig) -> list[dict]:
    rng = random.Random(cfg.seed + 1)
    records: list[dict] = []
    for g in groups:
        records.extend(_make_pairs(g, cfg, rng))
    rng.shuffle(records)
    return records


def build_splits(cfg: DataConfig) -> tuple[list[dict], list[dict]]:
    """Build training and validation records."""
    groups = load_groups(cfg)
    train_g, val_g = split_groups(groups, cfg)
    return build_records(train_g, cfg), build_records(val_g, cfg)
