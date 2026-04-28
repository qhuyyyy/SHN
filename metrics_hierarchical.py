"""
Các hàm metrics:
    - Accuracy / Precision / Recall / F1-score cho 3 head
    - Hierarchy Violation Rate (HVR)
    - Clinical Error Severity Score
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

from hierarchy import clinical_error_severity


@torch.no_grad()
def compute_basic_metrics(
    logits: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    Tính các metrics cơ bản: Accuracy, Precision, Recall, F1-score cho từng head.
    Sử dụng macro và weighted average cho multi-class classification.
    """
    out: Dict[str, float] = {}
    
    for key in ["anatomy", "disease_group", "fine"]:
        logit = logits[key]
        y = targets[key]
        pred = logit.argmax(dim=1)
        
        # Accuracy
        acc = (pred == y).float().mean().item()
        out[f"acc_{key}"] = acc
        
        # Chuyển sang numpy để tính Precision, Recall, F1
        pred_np = pred.cpu().numpy()
        target_np = y.cpu().numpy()
        
        # Macro average (unweighted mean)
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            target_np, pred_np, average='macro', zero_division=0.0
        )
        out[f"precision_{key}_macro"] = float(precision_macro)
        out[f"recall_{key}_macro"] = float(recall_macro)
        out[f"f1_{key}_macro"] = float(f1_macro)
        
        # Weighted average (weighted by support)
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            target_np, pred_np, average='weighted', zero_division=0.0
        )
        out[f"precision_{key}_weighted"] = float(precision_weighted)
        out[f"recall_{key}_weighted"] = float(recall_weighted)
        out[f"f1_{key}_weighted"] = float(f1_weighted)
    
    return out


@torch.no_grad()
def compute_hierarchy_violation_rate(
    logits: Dict[str, torch.Tensor],
) -> float:
    """
    HVR: tỷ lệ mẫu mà dự đoán anatomy/disease không khớp
    với anatomy/disease suy ra từ dự đoán fine.
    """
    logit_anat = logits["anatomy"]
    logit_dis = logits["disease_group"]
    logit_fine = logits["fine"]

    pred_anat = logit_anat.argmax(dim=1)
    pred_dis = logit_dis.argmax(dim=1)
    pred_fine = logit_fine.argmax(dim=1)

    n = pred_fine.shape[0]
    if n == 0:
        return 0.0

    from hierarchy import get_indices_from_fine_index

    viol = 0
    for a, d, f in zip(pred_anat.tolist(), pred_dis.tolist(), pred_fine.tolist()):
        true_a, true_d = get_indices_from_fine_index(int(f))
        if a != true_a or d != true_d:
            viol += 1
    return float(viol) / float(n)


@torch.no_grad()
def compute_clinical_error_severity_score(
    logits: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
) -> float:
    """
    Trung bình mức độ nghiêm trọng lâm sàng cho các dự đoán sai của fine head.
    """
    logit_fine = logits["fine"]
    y_fine = targets["fine"]
    pred_fine = logit_fine.argmax(dim=1)

    severities = []
    for t, p in zip(y_fine.tolist(), pred_fine.tolist()):
        if t == p:
            continue
        severities.append(clinical_error_severity(int(t), int(p)))

    if not severities:
        return 0.0
    return float(sum(severities) / len(severities))



