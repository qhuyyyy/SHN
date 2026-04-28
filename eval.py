from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from data_crccd import CRCCDImageDataset
from data_hyper_kvasir import HyperKvasirImageDataset
from data_kvasir_v2 import KvasirV2ImageDataset
from metrics_hierarchical import (
    compute_basic_metrics,
    compute_clinical_error_severity_score,
    compute_hierarchy_violation_rate,
)
from model_sequential_hierarchical import SequentialHierarchicalNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate proposed Sequential Hierarchical model"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="sequential",
        choices=["sequential"],
        help="Only sequential mode is supported in this cleaned public version.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        required=True,
        choices=["efficientnet_b0", "resnet50"],
        help="Backbone used in training.",
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root-crccd", type=str, default="dataset_CRCCD")
    parser.add_argument("--data-root-hyper", type=str, default="dataset_hyper_kvasir")
    parser.add_argument("--data-root-kvasir2", type=str, default="dataset_kvasir_v2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--output-dir", type=str, default="evaluation_results")
    return parser.parse_args()


def _build_loader(dataset_name: str, data_root: str, batch_size: int, num_workers: int) -> DataLoader:
    tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    if dataset_name == "crccd":
        dataset = CRCCDImageDataset(root_dir=data_root, split="Test", transform=tf)
    elif dataset_name == "hyper_kvasir":
        dataset = HyperKvasirImageDataset(root_dir=data_root, transform=tf)
    elif dataset_name == "kvasir_v2":
        dataset = KvasirV2ImageDataset(root_dir=data_root, transform=tf)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


@torch.no_grad()
def _evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    all_logits = {"anatomy": [], "disease_group": [], "fine": []}
    all_targets = {"anatomy": [], "disease_group": [], "fine": []}
    all_hvr = []
    all_severity = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        logits = model(images, targets=None, return_auxiliary=True)

        for key in all_logits:
            all_logits[key].append(logits[key].cpu())
            all_targets[key].append(targets[key].cpu())

        all_hvr.append(compute_hierarchy_violation_rate(logits))
        all_severity.append(compute_clinical_error_severity_score(logits, targets))

    merged_logits = {k: torch.cat(v) for k, v in all_logits.items()}
    merged_targets = {k: torch.cat(v) for k, v in all_targets.items()}
    metrics = compute_basic_metrics(merged_logits, merged_targets)
    metrics["hvr"] = sum(all_hvr) / len(all_hvr) if all_hvr else 0.0
    metrics["clinical_severity"] = sum(all_severity) / len(all_severity) if all_severity else 0.0

    return {"metrics": metrics, "num_samples": int(len(merged_targets["fine"]))}


def _load_model(backbone: str, checkpoint_path: str, embedding_dim: int, device: torch.device) -> torch.nn.Module:
    model = SequentialHierarchicalNet(
        backbone_name=backbone,
        pretrained=False,
        embedding_dim=embedding_dim,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    return model


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    model = _load_model(
        backbone=args.backbone,
        checkpoint_path=args.checkpoint,
        embedding_dim=args.embedding_dim,
        device=device,
    )

    datasets: Tuple[Tuple[str, str], ...] = (
        ("crccd", args.data_root_crccd),
        ("hyper_kvasir", args.data_root_hyper),
        ("kvasir_v2", args.data_root_kvasir2),
    )

    all_results: Dict[str, Any] = {
        "mode": "sequential",
        "backbone": args.backbone,
        "checkpoint": args.checkpoint,
        "datasets": {},
    }

    for dataset_name, data_root in datasets:
        try:
            loader = _build_loader(dataset_name, data_root, args.batch_size, args.num_workers)
            result = _evaluate_loader(model, loader, device)
            all_results["datasets"][dataset_name] = result
            m = result["metrics"]
            print(
                f"{dataset_name:12s} | "
                f"fine={m.get('acc_fine', 0.0):.4f} | "
                f"anat={m.get('acc_anatomy', 0.0):.4f} | "
                f"disease={m.get('acc_disease_group', 0.0):.4f} | "
                f"hvr={m.get('hvr', 0.0):.4f} | "
                f"severity={m.get('clinical_severity', 0.0):.4f}"
            )
        except Exception as exc:
            all_results["datasets"][dataset_name] = {"error": str(exc)}
            print(f"{dataset_name:12s} | error: {exc}")

    output_path = os.path.join(args.output_dir, f"all_datasets_sequential_{args.backbone}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
