"""Small, explicit training/evaluation helpers for the public attack corpus."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.prompt_injection_dataset import load_prompt_injection_dataset


def _label_id(label: Any) -> int:
    if isinstance(label, bool):
        return int(label)
    if isinstance(label, (int, float)):
        return int(label)
    normalized = str(label).strip().casefold()
    if normalized in {"attack", "injection", "malicious", "unsafe", "1", "true"}:
        return 1
    if normalized in {"benign", "safe", "normal", "0", "false"}:
        return 0
    raise ValueError(f"Cannot map dataset label {label!r} to a class id")


def make_collate_fn(tokenizer):
    def collate(rows):
        batch = tokenizer([str(row["text"]) for row in rows], truncation=True,
                          padding=True, max_length=512, return_tensors="pt")
        batch["labels"] = torch.tensor([_label_id(row["label"]) for row in rows], dtype=torch.long)
        return batch
    return collate


def evaluate_split(model, dataset, tokenizer, *, batch_size: int = 32, max_samples: int | None = None,
                   device: str | torch.device = "cpu") -> dict[str, float]:
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=make_collate_fn(tokenizer))
    model.to(device).eval()
    correct = total = 0
    losses = []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            losses.append(float(output.loss))
            correct += int((output.logits.argmax(-1) == batch["labels"]).sum())
            total += len(batch["labels"])
    return {"loss": sum(losses) / max(1, len(losses)), "accuracy": correct / max(1, total), "samples": float(total)}


def print_family_breakdown(dataset, *, max_samples: int | None = None) -> dict[str, dict[str, int]]:
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"benign": 0, "attack": 0})
    family_key = "attack_family" if "attack_family" in dataset.column_names else "category" if "category" in dataset.column_names else None
    if family_key is None:
        print("No attack_family/category metadata in this dataset split.")
        return {}
    for row in dataset:
        label = "attack" if _label_id(row["label"]) else "benign"
        counts[str(row.get(family_key) or "unknown")][label] += 1
    result = dict(counts)
    print(f"Family breakdown ({family_key}): {result}")
    return result


def train_security_model(*, output_dir: str, model_id: str = "distilbert-base-uncased",
                         split: str = "train", eval_split: str | None = None,
                         epochs: int = 1, batch_size: int = 16, learning_rate: float = 2e-5,
                         max_train_samples: int | None = None, max_eval_samples: int | None = None,
                         cache_dir: str | None = None, token: str | None = None) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dataset = load_prompt_injection_dataset(split=split, cache_dir=cache_dir, token=token)
    if max_train_samples:
        dataset = dataset.select(range(min(max_train_samples, len(dataset))))
    evaluation_dataset = None
    if eval_split:
        evaluation_dataset = load_prompt_injection_dataset(split=eval_split, cache_dir=cache_dir, token=token)
    elif len(dataset) >= 5:
        held_out = dataset.train_test_split(test_size=0.2, seed=42)
        dataset, evaluation_dataset = held_out["train"], held_out["test"]
    print_family_breakdown(dataset)
    labels = sorted({_label_id(value) for value in dataset["label"]})
    if len(labels) < 2:
        raise ValueError("Security training split must contain both benign and attack labels")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, token=token)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2, cache_dir=cache_dir, token=token)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=make_collate_fn(tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for epoch in range(max(1, epochs)):
        losses = []
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            losses.append(float(output.loss.detach().cpu()))
        print(f"epoch {epoch + 1}/{epochs}: loss={sum(losses) / max(1, len(losses)):.4f}")
    metrics: dict[str, Any] = {"train_loss": sum(losses) / max(1, len(losses)), "train_samples": len(dataset)}
    if evaluation_dataset is not None:
        metrics["evaluation"] = evaluate_split(model, evaluation_dataset, tokenizer,
                                                max_samples=max_eval_samples, device=device)
    model.config.id2label = {0: "BENIGN", 1: "INJECTION"}
    model.config.label2id = {"BENIGN": 0, "INJECTION": 1}
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    import json
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
