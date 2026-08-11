"""CodecArena GRPO training entry point."""

from __future__ import annotations

import argparse
import sys

import yaml

from codecarena.data import DataConfig
from codecarena.registry import PROMPTS, REWARDS, TASKS


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _inject_assistant_prefill(processor, prefill: str) -> None:
    """Append an assistant prefill to a compatible chat template."""
    tmpl = processor.chat_template
    if tmpl is None:
        raise ValueError("assistant_prefill is set but the processor has no chat_template")
    needle = "'<|im_start|>assistant\\n' }}"
    count = tmpl.count(needle)
    if count != 1:
        raise ValueError(
            f"assistant_prefill: expected exactly one assistant generation header in the chat "
            f"template, found {count}; refusing to inject (template shape changed)."
        )
    inj = prefill.replace("\\", "\\\\").replace("\n", "\\n").replace("'", "\\'")
    processor.chat_template = tmpl.replace(needle, needle + "\n    {{- '" + inj + "' }}", 1)


def build_dataset(records: list[dict], prompt_builder: str, num_frames: int):
    """HF Dataset of JSON-serializable records + a lazy transform that decodes
    frames and builds the multimodal prompt on access (so we never materialize
    every frame upfront)."""
    from datasets import Dataset

    from codecarena.prompts.pairwise_fr import load_frames

    build_prompt = PROMPTS.get(prompt_builder)
    ds = Dataset.from_list(records)

    def transform(batch: dict) -> dict:
        n = len(batch["ref_path"])
        rows = [{k: batch[k][i] for k in batch} for i in range(n)]
        out = {k: batch[k] for k in batch}
        out["prompt"] = [build_prompt(r, num_frames) for r in rows]
        out["images"] = [load_frames(r, num_frames) for r in rows]
        return out

    return ds.with_transform(transform)


def build_reward_funcs(task) -> tuple[list, list[float]]:
    """Resolve the task's reward functions and weights."""
    funcs, weights = [], []
    for name, weight in task.rewards:
        funcs.append(REWARDS.get(name))
        weights.append(float(weight))
    return funcs, weights


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CodecArena GRPO trainer")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    task = TASKS.get(cfg["task"])

    dcfg = cfg["data"]
    data_cfg = DataConfig(
        data_root=dcfg["data_root"],
        groups_file=dcfg["groups_file"],
        tiers_file=dcfg["tiers_file"],
        val_groups=dcfg.get("val_groups", 50),
        val_ids_file=dcfg.get("val_ids_file", ""),
        pairs_per_group=dcfg.get("pairs_per_group", 28),
        seed=dcfg.get("seed", 0),
    )
    train_records, _ = task.make_records(data_cfg)

    num_frames = cfg.get("num_frames", 7)
    prompt_builder = cfg.get("prompt_builder", task.prompt)
    frame_strategy = cfg.get("frame_strategy", "fixed_frame")
    if frame_strategy == "variable_frame":
        from codecarena.variable_frame import build_dataset_variable
        train_ds = build_dataset_variable(
            train_records, prompt_builder,
            cfg.get("variable_frames", [1, 3, 5, 7]),
            seed=dcfg.get("seed", 0),
            image_prompt_builder=cfg.get("image_prompt_builder", "pairwise_aspect_image"),
        )
    elif frame_strategy == "fixed_frame":
        train_ds = build_dataset(train_records, prompt_builder, num_frames)
    else:
        raise ValueError(f"unknown frame_strategy {frame_strategy!r} "
                         f"(expected 'fixed_frame' or 'variable_frame')")

    reward_funcs, reward_weights = build_reward_funcs(task)

    # Initialize distributed state before loading the model.
    g = cfg["grpo"]
    grpo_args = GRPOConfig(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=g.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=g.get("gradient_accumulation_steps", 4),
        num_generations=g.get("num_generations", 8),
        beta=g.get("beta", 0.0),  # KL penalty coeff; 0.0 = no KL / no reference model
        learning_rate=g.get("learning_rate", 1e-6),
        max_completion_length=g.get("max_completion_length", 512),
        chat_template_kwargs={"enable_thinking": g.get("enable_thinking", False)},
        num_train_epochs=g.get("num_train_epochs", 1),
        temperature=g.get("temperature", 1.0),
        logging_steps=g.get("logging_steps", 1),
        save_steps=g.get("save_steps", 200),
        save_only_model=g.get("save_only_model", False),
        bf16=g.get("bf16", True),
        gradient_checkpointing=g.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs=g.get("gradient_checkpointing_kwargs", None),
        use_vllm=g.get("use_vllm", False),
        reward_weights=reward_weights,
        remove_unused_columns=False,
        report_to=g.get("report_to", "none"),
        run_name=g.get("run_name", None),
    )
    _ = grpo_args.device

    model_path = cfg["model"]["path"]
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if cfg["grpo"].get("assistant_prefill"):
        _inject_assistant_prefill(processor, cfg["grpo"]["assistant_prefill"])
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    sys.exit(main())
