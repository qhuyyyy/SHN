"""
Huấn luyện mô hình Sequential Hierarchical Learning (True Hierarchical Learning).

Mô hình này học tuần tự:
1. Anatomy từ features
2. Disease Group từ features + anatomy embedding
3. Fine-grained từ features + anatomy embedding + disease embedding

Ví dụ:
    python train_sequential_hierarchical.py \
        --data-root "dataset_CRCCD" \
        --epochs 30 \
        --batch-size 16 \
        --lr 1e-4 \
        --backbone efficientnet_b0 \
        --log-json "logs_sequential_efficientnet_b0.json"
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data_crccd import CRCCDImageDataset
from hierarchy import ANATOMY_CLASSES, DISEASE_GROUP_CLASSES, FINE_CLASSES
from metrics_hierarchical import (
    compute_basic_metrics,
    compute_hierarchy_violation_rate,
    compute_clinical_error_severity_score,
)
from model_sequential_hierarchical import SequentialHierarchicalNet


def build_dataloaders(
    data_root: str, 
    batch_size: int, 
    num_workers: int = 4,
    use_strong_aug: bool = True,
):
    """
    Build dataloaders với data augmentation.
    """
    if use_strong_aug:
        train_tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33)),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_ds = CRCCDImageDataset(root_dir=data_root, split="Train", transform=train_tf)
    val_ds = CRCCDImageDataset(root_dir=data_root, split="Test", transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """
    Focal Loss: Tập trung vào hard examples
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """
    ce_loss = nn.CrossEntropyLoss(reduction='none')(logits, targets)
    pt = torch.exp(-ce_loss)  # p_t: probability of true class
    focal_loss = alpha * (1 - pt) ** gamma * ce_loss
    return focal_loss.mean()


def train_one_epoch(
    model: torch.nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    weight_anatomy: float = 1.0,
    weight_disease: float = 1.5,  # Tăng weight cho disease
    weight_fine: float = 1.0,
    label_smoothing: float = 0.1,  # Label smoothing để giảm overfitting
    use_focal_loss_disease: bool = True,  # Dùng focal loss cho disease
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> Dict[str, float]:
    model.train()
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    running = {
        "loss": 0.0,
        "ce_anatomy": 0.0,
        "ce_disease": 0.0,
        "ce_fine": 0.0,
        "ce_disease_auxiliary": 0.0,
    }
    n_batches = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        optimizer.zero_grad()
        
        # Forward pass với teacher forcing (truyền targets)
        logits = model(images, targets=targets)
        
        # Tính loss cho cả 3 levels với label smoothing
        ce_anat = ce(logits["anatomy"], targets["anatomy"])
        
        # Dùng Focal Loss cho disease để tập trung vào hard examples
        if use_focal_loss_disease:
            ce_dis = focal_loss(logits["disease_group"], targets["disease_group"], focal_alpha, focal_gamma)
        else:
            ce_dis = ce(logits["disease_group"], targets["disease_group"])
        
        ce_fine = ce(logits["fine"], targets["fine"])
        
        # Auxiliary loss: dự đoán disease trực tiếp từ features
        ce_dis_aux = 0.0
        if "disease_auxiliary" in logits:
            ce_dis_aux = ce(logits["disease_auxiliary"], targets["disease_group"])
        
        # Weighted loss: tăng trọng số cho disease để cải thiện accuracy
        # Thêm auxiliary loss với weight nhỏ hơn (0.3) để không làm mất tính tuần tự
        loss = (weight_anatomy * ce_anat + 
                weight_disease * ce_dis + 
                weight_fine * ce_fine +
                0.3 * ce_dis_aux)  # Auxiliary loss giúp disease học tốt hơn
        
        loss.backward()
        optimizer.step()

        running["loss"] += loss.item()
        running["ce_anatomy"] += float(ce_anat.item())
        running["ce_disease"] += float(ce_dis.item())
        running["ce_fine"] += float(ce_fine.item())
        if ce_dis_aux > 0:
            running["ce_disease_auxiliary"] = running.get("ce_disease_auxiliary", 0.0) + float(ce_dis_aux.item())
        n_batches += 1

    for k in running:
        if k == "ce_disease_auxiliary" and running[k] == 0.0:
            continue  # Bỏ qua nếu không có auxiliary loss
        running[k] /= max(1, n_batches)
    return running


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    
    # Collect all predictions and targets
    all_logits = {"anatomy": [], "disease_group": [], "fine": []}
    all_targets = {"anatomy": [], "disease_group": [], "fine": []}
    all_hvr_values = []
    all_severity_values = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}
        
        # Inference: không truyền targets (dùng predictions), có auxiliary để ensemble
        logits = model(images, targets=None, return_auxiliary=True)

        for key in all_logits:
            all_logits[key].append(logits[key].cpu())
            all_targets[key].append(targets[key].cpu())
        
        # Tính HVR và Severity
        hvr = compute_hierarchy_violation_rate(logits)
        sev = compute_clinical_error_severity_score(logits, targets)
        all_hvr_values.append(hvr)
        all_severity_values.append(sev)

    # Aggregate all predictions and targets
    aggregated_logits = {key: torch.cat(all_logits[key]) for key in all_logits}
    aggregated_targets = {key: torch.cat(all_targets[key]) for key in all_targets}

    # Compute all metrics on aggregated data
    metrics = compute_basic_metrics(aggregated_logits, aggregated_targets)
    metrics["hvr"] = sum(all_hvr_values) / len(all_hvr_values) if all_hvr_values else 0.0
    metrics["clinical_severity"] = sum(all_severity_values) / len(all_severity_values) if all_severity_values else 0.0
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Sequential Hierarchical Model")
    parser.add_argument("--data-root", type=str, required=True, help="Path to CRCCD dataset")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--backbone", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    parser.add_argument("--no-pretrained", action="store_true", help="Don't use pretrained weights")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of workers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="checkpoints_sequential", help="Output directory")
    parser.add_argument("--log-json", type=str, default=None, help="Path to save training log JSON")
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding dimension for anatomy/disease")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--weight-anatomy", type=float, default=1.0, help="Loss weight for anatomy")
    parser.add_argument("--weight-disease", type=float, default=1.5, help="Loss weight for disease (tăng để cải thiện disease acc)")
    parser.add_argument("--weight-fine", type=float, default=1.0, help="Loss weight for fine-grained")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="Label smoothing factor (0.0 = no smoothing)")
    parser.add_argument("--use-focal-loss-disease", action="store_true", default=True, help="Use focal loss for disease (tập trung vào hard examples)")
    parser.add_argument("--focal-alpha", type=float, default=0.25, help="Focal loss alpha parameter")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal loss gamma parameter")
    parser.add_argument("--use-ensemble", action="store_true", help="Use ensemble prediction (kết hợp main và auxiliary). Tắt mặc định để so sánh công bằng.")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Build dataloaders
    train_loader, val_loader = build_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_strong_aug=True,
    )
    
    # Initialize model
    model = SequentialHierarchicalNet(
        backbone_name=args.backbone,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
        embedding_dim=args.embedding_dim,
        use_teacher_forcing=True,  # Dùng teacher forcing trong training
        use_ensemble=getattr(args, "use_ensemble", False),  # Tắt mặc định để so sánh công bằng
    ).to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    
    best_acc_fine = 0.0
    history = []
    
    print(f"Training Sequential Hierarchical Model")
    print(f"Backbone: {args.backbone}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Device: {device}")
    print("-" * 60)
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_stats = train_one_epoch(
            model, 
            None, 
            optimizer, 
            train_loader, 
            device, 
            epoch,
            weight_anatomy=args.weight_anatomy,
            weight_disease=args.weight_disease,
            weight_fine=args.weight_fine,
            label_smoothing=args.label_smoothing,
            use_focal_loss_disease=args.use_focal_loss_disease,
            focal_alpha=args.focal_alpha,
            focal_gamma=args.focal_gamma,
        )
        
        # Evaluate
        val_metrics = evaluate(model, val_loader, device)
        
        # Update learning rate
        scheduler.step()
        
        # Save best model
        if val_metrics["acc_fine"] > best_acc_fine:
            best_acc_fine = val_metrics["acc_fine"]
            checkpoint = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_stats": val_metrics,
                "args": vars(args),
            }
            torch.save(
                checkpoint,
                os.path.join(args.output_dir, f"best_sequential_{args.backbone}.pth")
            )
        
        # Log
        log_entry = {
            "epoch": epoch,
            "train": train_stats,
            "val": val_metrics,
        }
        history.append(log_entry)
        
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_stats['loss']:.4f} | "
            f"Val Fine Acc: {val_metrics['acc_fine']:.4f} | "
            f"Val HVR: {val_metrics['hvr']:.4f} | "
            f"Val Severity: {val_metrics['clinical_severity']:.4f}"
        )
    
    # Save training history
    if args.log_json:
        with open(args.log_json, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        print(f"\nTraining log saved to: {args.log_json}")
    
    print(f"\nBest Fine-grained Accuracy: {best_acc_fine:.4f}")
    print(f"Best model saved to: {os.path.join(args.output_dir, f'best_sequential_{args.backbone}.pth')}")


if __name__ == "__main__":
    main()

