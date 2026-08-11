"""Facet-scoring task with assistant-prefilled reasoning."""
from __future__ import annotations

from dataclasses import dataclass

from codecarena.data import DataConfig, build_splits
from codecarena.parsing_aspect import parse_aspect_verdict
from codecarena.registry import TASKS


@dataclass
class PairwiseAspectBTThinkPrefillTask:
    name: str = "pairwise_aspect_bt_think_prefill"
    prompt: str = "pairwise_aspect_frames_think"
    rewards: tuple = (("format_aspect", 1.0), ("bt_aspect", 1.0), ("score_reg", 1.0),
                      ("dim_bt", 0.2), ("think_format_prefill", 0.2))

    def parse_output(self, text: str):
        return parse_aspect_verdict(text)

    def make_records(self, data_cfg: DataConfig):
        data_cfg.task = "pairwise_aspect_bt"
        return build_splits(data_cfg)


TASKS.register("pairwise_aspect_bt_think_prefill")(PairwiseAspectBTThinkPrefillTask())
