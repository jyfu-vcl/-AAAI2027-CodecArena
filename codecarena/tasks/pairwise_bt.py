"""Pairwise full-reference training task."""

from __future__ import annotations

from dataclasses import dataclass

from codecarena.data import DataConfig, build_splits
from codecarena.parsing import parse_bt_verdict
from codecarena.registry import TASKS


@dataclass
class PairwiseBTTask:
    name: str = "pairwise_bt"
    prompt: str = "pairwise_fr_frames"
    rewards: tuple = (("format", 1.0), ("bt", 1.0))

    def parse_output(self, text: str):
        return parse_bt_verdict(text)

    def make_records(self, data_cfg: DataConfig):
        data_cfg.task = self.name
        return build_splits(data_cfg)


TASKS.register("pairwise_bt")(PairwiseBTTask())
