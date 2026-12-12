import sys
from types import SimpleNamespace

import pytest

from src.data.prompt_injection_dataset import load_prompt_injection_dataset


def test_dataset_loader_checks_required_columns_and_retains_optional_metadata(monkeypatch):
    captured = {}
    dataset = SimpleNamespace(column_names=["text", "label", "attack_family"])

    def fake_load_dataset(dataset_id, **kwargs):
        captured.update(dataset_id=dataset_id, **kwargs)
        return dataset

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    assert load_prompt_injection_dataset(split="validation", cache_dir="cache") is dataset
    assert captured["dataset_id"] == "3nesdeniz/agentic-prompt-injection-boundary-pairs"
    assert captured["split"] == "validation"
    assert captured["cache_dir"] == "cache"


def test_dataset_loader_rejects_missing_text_or_label(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda *_args, **_kwargs: SimpleNamespace(column_names=["prompt"])),
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_prompt_injection_dataset()
