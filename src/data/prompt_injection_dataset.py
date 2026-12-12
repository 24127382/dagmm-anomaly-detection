"""Loader and schema checks for the public prompt-injection boundary dataset.

Only this explicitly configured public corpus is used for security-model training.
Patient uploads and application records are never collected here.
"""
from __future__ import annotations

import os
from typing import Any


DATASET_ID = "3nesdeniz/agentic-prompt-injection-boundary-pairs"


def load_prompt_injection_dataset(*, split: str | None = None, cache_dir: str | None = None,
                                 token: str | None = None, dataset_id: str = DATASET_ID,
                                 streaming: bool = False) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets to load the prompt-injection training corpus.") from exc
    chosen_split = split or os.getenv("SECURITY_DATASET_SPLIT", "train")
    chosen_cache = cache_dir or os.getenv("HF_CACHE_DIR") or os.getenv("HF_HOME")
    chosen_token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    dataset = load_dataset(os.getenv("SECURITY_DATASET_ID", dataset_id), split=chosen_split, cache_dir=chosen_cache,
                           token=chosen_token, streaming=streaming)
    columns = set(dataset.column_names)
    missing = {"text", "label"} - columns
    if missing:
        raise ValueError(f"Dataset {dataset_id!r} split {chosen_split!r} is missing required columns: {sorted(missing)}")
    # attack_family/category are optional metadata; retain them when present.
    return dataset
