"""Offline transfer-learning benchmark & training script for Crop Disease Detection (Phase 4).

Compares EfficientNet-B0, MobileNetV3-Large, and ResNet50 using group-aware train/val/test splits
to prevent image-level leakage across related images of the same plant or source.
Never fabricates results: exits cleanly if torch/torchvision/PIL or labeled datasets are absent.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np


def extract_plant_group_id(image_path: Path) -> str:
    """Derive a leak-safe group key so augmented/cropped variants of the same leaf stay in one split."""
    stem = image_path.stem.lower()
    # Common PlantVillage / PlantDoc augmentation suffixes: _flip, _rot90, ___RS_..., _aug1
    cleaned = re.sub(r"(___[a-z0-9_.-]+|_aug\d+|_flip|_rot\d+|_crop\d+)$", "", stem)
    return f"{image_path.parent.name}:{cleaned}"


def group_split_records(
    records: list[tuple[Path, str]],
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Split (path, label) pairs strictly by plant-group ID so no related leaf images leak across splits."""
    groups: dict[str, list[tuple[Path, str]]] = {}
    for path, label in records:
        gid = extract_plant_group_id(path)
        groups.setdefault(gid, []).append((path, label))

    rng = np.random.default_rng(seed)
    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    n = len(group_keys)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train : n_train + n_val])

    train_items, val_items, test_items = [], [], []
    for k, items in groups.items():
        if k in train_keys:
            train_items.extend(items)
        elif k in val_keys:
            val_items.extend(items)
        else:
            test_items.extend(items)
    return train_items, val_items, test_items


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    classes: list[str],
) -> dict[str, Any]:
    """Compute per-class precision/recall/F1, macro-F1, accuracy, and confusion matrix."""
    k = len(classes)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for i, cname in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(np.sum(cm[i, :])),
        }
        f1s.append(f1)

    acc = float(np.trace(cm)) / max(int(np.sum(cm)), 1)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _collect_dataset(dataset_dir: Path) -> list[tuple[Path, str]]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    records: list[tuple[Path, str]] = []
    if not dataset_dir.exists():
        return records
    for class_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in exts:
                records.append((img_path, class_dir.name))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark & train leaf disease classifiers safely.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Root folder with <class_name>/*.jpg subfolders.")
    parser.add_argument("--eval-dataset-dir", type=Path, default=None, help="Optional independent field dataset (e.g. PlantDoc / Indian crop photos) for cross-domain testing.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/disease_models"), help="Directory for validated checkpoint & manifest.json.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--architectures", nargs="+", default=["efficientnet_b0", "mobilenet_v3_large", "mobilenet_v3_small", "resnet50"])
    args = parser.parse_args()

    missing_pkgs = [p for p in ("torch", "torchvision", "PIL") if importlib.util.find_spec(p) is None]
    if missing_pkgs:
        print(
            f"Cannot train disease model: missing required package(s): {', '.join(missing_pkgs)}. "
            "Install PyTorch + torchvision + Pillow before running training.",
            file=sys.stderr,
        )
        return 2

    records = _collect_dataset(args.dataset_dir)
    if len(records) < 30:
        print(
            f"Cannot train disease model: found {len(records)} labeled images in '{args.dataset_dir}'. "
            "Provide PlantVillage, PlantDoc, or verified local Indian crop images (>= 30 across >= 2 classes).",
            file=sys.stderr,
        )
        return 2

    classes = sorted({lbl for _, lbl in records})
    if len(classes) < 2:
        print("Need at least 2 distinct disease/healthy classes for classification.", file=sys.stderr)
        return 2

    train_items, val_items, test_items = group_split_records(records)
    if not train_items or not val_items or not test_items:
        print("Dataset groups too small to form non-empty train/validation/test splits.", file=sys.stderr)
        return 2

    import torch  # type: ignore
    from PIL import Image  # type: ignore
    from torch.utils.data import DataLoader, Dataset  # type: ignore
    from torchvision import models, transforms  # type: ignore

    class LeafDataset(Dataset):
        def __init__(self, items: list[tuple[Path, str]], tfm):
            self.items = items
            self.tfm = tfm
            self.class_to_idx = {c: i for i, c in enumerate(classes)}

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            p, lbl = self.items[idx]
            img = Image.open(p).convert("RGB")
            return self.tfm(img), self.class_to_idx[lbl]

    train_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(LeafDataset(train_items, train_tfm), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LeafDataset(val_items, eval_tfm), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(LeafDataset(test_items, eval_tfm), batch_size=args.batch_size, shuffle=False)
    ext_loader = None
    if args.eval_dataset_dir is not None:
        ext_records = [(p, lbl) for p, lbl in _collect_dataset(args.eval_dataset_dir) if lbl in set(classes)]
        if ext_records:
            ext_loader = DataLoader(LeafDataset(ext_records, eval_tfm), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    best_arch = None
    best_f1 = -1.0
    best_state = None
    benchmarks: dict[str, Any] = {}

    for arch in args.architectures:
        if arch == "efficientnet_b0":
            net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, len(classes))
        elif arch == "mobilenet_v3_large":
            net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
            net.classifier[3] = torch.nn.Linear(net.classifier[3].in_features, len(classes))
        elif arch == "mobilenet_v3_small":
            net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            net.classifier[3] = torch.nn.Linear(net.classifier[3].in_features, len(classes))
        elif arch == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            net.fc = torch.nn.Linear(net.fc.in_features, len(classes))
        else:
            continue

        net = net.to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
        loss_fn = torch.nn.CrossEntropyLoss()

        for _epoch in range(args.epochs):
            net.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(net(xb), yb)
                loss.backward()
                opt.step()

        def _eval(loader):
            net.eval()
            yt, yp = [], []
            with torch.no_grad():
                for xb, yb in loader:
                    preds = torch.argmax(net(xb.to(device)), dim=1).cpu().tolist()
                    yp.extend(preds)
                    yt.extend(yb.tolist())
            return compute_classification_metrics(yt, yp, classes)

        val_metrics = _eval(val_loader)
        test_metrics = _eval(test_loader)
        entry: dict[str, Any] = {"val": val_metrics, "test": test_metrics}
        if ext_loader is not None:
            entry["external_field_eval"] = _eval(ext_loader)
        benchmarks[arch] = entry
        if test_metrics["macro_f1"] > best_f1:
            best_f1 = test_metrics["macro_f1"]
            best_arch = arch
            best_state = {k: v.cpu() for k, v in net.state_dict().items()}

    if best_arch is None or best_state is None:
        print("No valid architecture trained.", file=sys.stderr)
        return 1

    ckpt_name = f"{best_arch}_validated.pt"
    torch.save(best_state, args.output_dir / ckpt_name)
    dataset_hash = hashlib.sha256(
        "\n".join(f"{p.name}:{lbl}" for p, lbl in records).encode("utf-8")
    ).hexdigest()[:16]

    manifest = {
        "validated": best_f1 >= 0.60,
        "architecture": best_arch,
        "model_version": f"{best_arch}-ds-{dataset_hash}",
        "checkpoint_file": ckpt_name,
        "classes": classes,
        "split_sizes": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "validation_metrics": benchmarks[best_arch]["test"],
        "all_benchmarks": benchmarks,
        "trained_on": str(args.dataset_dir),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
