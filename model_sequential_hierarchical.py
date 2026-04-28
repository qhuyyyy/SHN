"""
Mô hình phân cấp tuần tự (Sequential Hierarchical Learning):
    - Step 1: Predict Anatomy từ features
    - Step 2: Predict Disease Group từ features + anatomy embedding
    - Step 3: Predict Fine-grained từ features + anatomy embedding + disease embedding
    
Đây là "True Hierarchical Learning" - học tuần tự theo đúng quy trình lâm sàng.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from hierarchy import ANATOMY_CLASSES, DISEASE_GROUP_CLASSES, FINE_CLASSES


class SequentialHierarchicalNet(nn.Module):
    """
    Sequential Hierarchical Network:
    - Anatomy head dự đoán từ features
    - Disease head dự đoán từ features + anatomy embedding
    - Fine-grained head dự đoán từ features + anatomy embedding + disease embedding
    """
    
    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.2,
        embedding_dim: int = 64,
        use_teacher_forcing: bool = True,  # Dùng true labels trong training
        use_ensemble: bool = False,  # Có dùng ensemble prediction không (để so sánh công bằng)
    ) -> None:
        super().__init__()
        
        # Khởi tạo backbone
        if backbone_name == "efficientnet_b0":
            backbone = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            )
            feature_dim = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
        elif backbone_name == "resnet50":
            backbone = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            )
            feature_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Backbone không được hỗ trợ: {backbone_name}")
        
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.use_teacher_forcing = use_teacher_forcing
        self.use_ensemble = use_ensemble
        
        # Embedding layers để encode predictions
        self.anatomy_embedding = nn.Embedding(len(ANATOMY_CLASSES), embedding_dim)
        self.disease_embedding = nn.Embedding(len(DISEASE_GROUP_CLASSES), embedding_dim)
        
        # Classification heads
        # Anatomy head: chỉ dùng features
        self.anatomy_head = nn.Linear(feature_dim, len(ANATOMY_CLASSES))
        
        # Disease head: dùng features + anatomy embedding (thêm hidden layer để tăng capacity)
        # Thêm attention mechanism để kết hợp features và anatomy embedding tốt hơn
        disease_hidden_dim = 256
        self.disease_attention = nn.Sequential(
            nn.Linear(feature_dim + embedding_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2),  # 2 gates: one for features, one for anatomy
            nn.Softmax(dim=1),
        )
        self.disease_fc1 = nn.Linear(feature_dim + embedding_dim, disease_hidden_dim)
        self.disease_bn1 = nn.BatchNorm1d(disease_hidden_dim)
        self.disease_dropout = nn.Dropout(dropout)
        self.disease_head = nn.Linear(disease_hidden_dim, len(DISEASE_GROUP_CLASSES))
        
        # Auxiliary disease head: dự đoán disease trực tiếp từ features (không qua anatomy)
        # Giúp disease học tốt hơn bằng cách có thêm supervision signal
        self.disease_auxiliary_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, len(DISEASE_GROUP_CLASSES)),
        )
        
        # Fine-grained head: dùng features + anatomy embedding + disease embedding
        self.fine_head = nn.Linear(feature_dim + embedding_dim * 2, len(FINE_CLASSES))
    
    def forward(
        self, 
        x: torch.Tensor,
        targets: Dict[str, torch.Tensor] | None = None,  # Cho teacher forcing
        return_auxiliary: bool = True,  # Có trả về auxiliary predictions không
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass với sequential prediction.
        
        Args:
            x: Input images
            targets: True labels (dùng cho teacher forcing trong training)
            return_auxiliary: Có trả về auxiliary disease predictions không
        
        Returns:
            Dict với logits cho cả 3 levels (+ auxiliary disease nếu return_auxiliary=True)
        """
        # Extract features từ backbone
        feats = self.backbone(x)
        feats = self.dropout(feats)
        
        # Step 1: Predict Anatomy
        anatomy_logits = self.anatomy_head(feats)
        
        # Auxiliary: Predict Disease trực tiếp từ features (không qua anatomy)
        disease_auxiliary_logits = None
        if return_auxiliary:
            disease_auxiliary_logits = self.disease_auxiliary_head(feats)
        
        # Lấy anatomy prediction hoặc true label (teacher forcing)
        if self.training and self.use_teacher_forcing and targets is not None:
            anatomy_pred = targets["anatomy"]  # Teacher forcing: dùng true label
        else:
            anatomy_pred = anatomy_logits.argmax(dim=1)  # Inference: dùng prediction
        
        anatomy_emb = self.anatomy_embedding(anatomy_pred)
        
        # Step 2: Predict Disease Group (dựa vào Anatomy)
        # Sử dụng attention để kết hợp features và anatomy embedding
        disease_input = torch.cat([feats, anatomy_emb], dim=1)
        attention_weights = self.disease_attention(disease_input)  # [B, 2]
        
        # Weighted combination: features và anatomy embedding
        weighted_feats = attention_weights[:, 0:1] * feats
        weighted_anatomy = attention_weights[:, 1:2] * anatomy_emb
        disease_input_attended = torch.cat([weighted_feats, weighted_anatomy], dim=1)
        
        # Thêm hidden layer với batch norm và dropout
        disease_hidden = F.relu(self.disease_bn1(self.disease_fc1(disease_input_attended)))
        disease_hidden = self.disease_dropout(disease_hidden)
        disease_logits = self.disease_head(disease_hidden)
        
        # Lấy disease prediction hoặc true label (teacher forcing)
        if self.training and self.use_teacher_forcing and targets is not None:
            disease_pred = targets["disease_group"]  # Teacher forcing: dùng true label
        else:
            disease_pred = disease_logits.argmax(dim=1)  # Inference: dùng prediction
        
        disease_emb = self.disease_embedding(disease_pred)
        
        # Step 3: Predict Fine-grained (dựa vào Anatomy + Disease)
        fine_input = torch.cat([feats, anatomy_emb, disease_emb], dim=1)
        fine_logits = self.fine_head(fine_input)
        
        result = {
            "anatomy": anatomy_logits,
            "disease_group": disease_logits,
            "fine": fine_logits,
        }
        
        # Thêm auxiliary disease logits nếu có
        if disease_auxiliary_logits is not None:
            result["disease_auxiliary"] = disease_auxiliary_logits
            
            # Ensemble: Kết hợp main và auxiliary disease predictions trong inference
            # Chỉ ensemble khi không training, có auxiliary, và use_ensemble=True
            # (Tắt mặc định để so sánh công bằng với các model khác)
            if not self.training and return_auxiliary and self.use_ensemble:
                # Soft ensemble: weighted average của probabilities
                disease_probs_main = F.softmax(disease_logits, dim=1)
                disease_probs_aux = F.softmax(disease_auxiliary_logits, dim=1)
                # Weight: 0.7 cho main, 0.3 cho auxiliary
                disease_probs_ensemble = 0.7 * disease_probs_main + 0.3 * disease_probs_aux
                # Convert back to logits (approximate)
                disease_logits_ensemble = torch.log(disease_probs_ensemble + 1e-8)
                result["disease_group"] = disease_logits_ensemble
        
        return result

