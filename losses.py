"""
Định nghĩa các hàm loss:
    - Cross-entropy cho 3 head
    - Hierarchical consistency loss
    - Clinical severity-aware loss
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from hierarchy import (
    FINE_CLASSES,
    get_indices_from_fine_index,
    clinical_error_severity,
)


class HierarchicalLoss(nn.Module):
    def __init__(
        self,
        alpha_consistency: float = 0.5,
        beta_severity: float = 0.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        # Thêm label_smoothing vào CrossEntropyLoss
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.alpha_consistency = alpha_consistency
        self.beta_severity = beta_severity

    def forward(
        self,
        logits: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Trả về dict gồm:
            - total_loss
            - ce_anatomy, ce_disease, ce_fine
            - consistency_loss
            - severity_loss
        """
        logit_anat = logits["anatomy"]
        logit_dis = logits["disease_group"]
        logit_fine = logits["fine"]

        y_anat = targets["anatomy"]
        y_dis = targets["disease_group"]
        y_fine = targets["fine"]

        ce_anat = self.ce(logit_anat, y_anat)
        ce_dis = self.ce(logit_dis, y_dis)
        ce_fine = self.ce(logit_fine, y_fine)

        base_loss = ce_anat + ce_dis + ce_fine

        # Consistency loss: phạt nếu anatomy/disease head khác với thông tin suy ra từ fine head
        with torch.no_grad():
            # suy ra anatomy & disease đúng theo true fine label
            true_anat_from_fine = []
            true_dis_from_fine = []
            for idx in y_fine.tolist():
                a_idx, d_idx = get_indices_from_fine_index(int(idx))
                true_anat_from_fine.append(a_idx)
                true_dis_from_fine.append(d_idx)
            true_anat_from_fine = torch.tensor(
                true_anat_from_fine, dtype=torch.long, device=y_fine.device
            )
            true_dis_from_fine = torch.tensor(
                true_dis_from_fine, dtype=torch.long, device=y_fine.device
            )

        cons_anat = self.ce(logit_anat, true_anat_from_fine)
        cons_dis = self.ce(logit_dis, true_dis_from_fine)
        consistency_loss = cons_anat + cons_dis

        # Severity-aware loss: tăng trọng số cho lỗi lâm sàng nặng khi dự đoán fine head
        probs_fine = F.log_softmax(logit_fine, dim=1).exp()
        # Lấy nhãn dự đoán argmax
        pred_fine = probs_fine.argmax(dim=1)

        severities = []
        for t, p in zip(y_fine.tolist(), pred_fine.tolist()):
            if t == p:
                severities.append(0.0)
            else:
                severities.append(clinical_error_severity(int(t), int(p)))
        severities_t = torch.tensor(severities, dtype=torch.float32, device=y_fine.device)

        # nhân severity vào CE từng mẫu
        log_probs = F.log_softmax(logit_fine, dim=1)
        n_classes = len(FINE_CLASSES)
        y_onehot = F.one_hot(y_fine, num_classes=n_classes).float()
        per_sample_ce = -(y_onehot * log_probs).sum(dim=1)

        severity_loss = (per_sample_ce * (1.0 + severities_t)).mean()

        total_loss = base_loss + self.alpha_consistency * consistency_loss + self.beta_severity * severity_loss

        return {
            "total_loss": total_loss,
            "ce_anatomy": ce_anat.detach(),
            "ce_disease": ce_dis.detach(),
            "ce_fine": ce_fine.detach(),
            "consistency_loss": consistency_loss.detach(),
            "severity_loss": severity_loss.detach(),
        }



