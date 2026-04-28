"""
Định nghĩa cấu trúc phân cấp nhãn và các hàm tiện ích
cho bài toán nội soi tiêu hóa (CRCCD + HyperKvasir).

Ý tưởng chính:
- 3 mức: Anatomy (vị trí), Disease Group (nhóm bệnh lý), Fine-grained (lớp chi tiết)
- Cung cấp:
    * Bảng ánh xạ fine_label -> (anatomy, disease_group)
    * Ma trận mức độ nghiêm trọng lỗi (clinical severity)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


ANATOMY_CLASSES: List[str] = ["Upper GI", "Colon", "Recto-anal"]
DISEASE_GROUP_CLASSES: List[str] = ["Normal", "Benign", "Pre-cancer", "Cancer"]


# Danh sách 14 lớp fine-grained trong CRCCD (tên = tên thư mục)
FINE_CLASSES: List[str] = [
    "ASCENDINGCOLON_ADENOCARCINOMA",
    "CASIGMOID_COLON",
    "CECUM",
    "COLONADENOCARCINOMA",
    "ESOPHAGITIS",
    "HEMORRHOID_suspected_CA_colon",
    "ILEOCECAL_GROWTH",
    "POLYPS",
    "PYLORUS",
    "RECTADENOCARCINOMA",
    "RECTGROWTH",
    "SQUAMUS_CELL_ANAL_CARCINOMA",
    "ULCERATIVE_COLITIS",
    "Z_LINE",
]


@dataclass(frozen=True)
class FineLabelInfo:
    fine_index: int
    fine_name: str
    anatomy_index: int
    anatomy_name: str
    disease_group_index: int
    disease_group_name: str


def build_fine_label_mapping() -> Dict[str, FineLabelInfo]:
    """
    Ánh xạ heuristic từ lớp CRCCD sang (Anatomy, Disease Group).
    Có thể chỉnh sửa/hoàn thiện sau cho phù hợp chuyên gia lâm sàng.
    """
    # Gán thủ công dựa trên hiểu biết lâm sàng cơ bản
    mapping_spec: Dict[str, Tuple[str, str]] = {
        # Colon / Cancer
        "ASCENDINGCOLON_ADENOCARCINOMA": ("Colon", "Cancer"),
        "COLONADENOCARCINOMA": ("Colon", "Cancer"),
        # Colon / Pre-cancer hoặc Benign nâng cao
        "POLYPS": ("Colon", "Pre-cancer"),
        "RECTGROWTH": ("Recto-anal", "Pre-cancer"),
        "ILEOCECAL_GROWTH": ("Colon", "Pre-cancer"),
        # Recto-anal / Cancer
        "RECTADENOCARCINOMA": ("Recto-anal", "Cancer"),
        "SQUAMUS_CELL_ANAL_CARCINOMA": ("Recto-anal", "Cancer"),
        "HEMORRHOID_suspected_CA_colon": ("Recto-anal", "Cancer"),
        # Viêm: Benign
        "ULCERATIVE_COLITIS": ("Colon", "Benign"),
        "ESOPHAGITIS": ("Upper GI", "Benign"),
        # Landmarks / Normal
        "CASIGMOID_COLON": ("Colon", "Normal"),
        "CECUM": ("Colon", "Normal"),
        "PYLORUS": ("Upper GI", "Normal"),
        "Z_LINE": ("Upper GI", "Normal"),
    }

    fine_to_info: Dict[str, FineLabelInfo] = {}

    for fine_idx, fine_name in enumerate(FINE_CLASSES):
        if fine_name not in mapping_spec:
            raise ValueError(
                f"Thiếu ánh xạ phân cấp cho lớp fine-grained: {fine_name}. "
                "Hãy bổ sung vào mapping_spec trong hierarchy.py."
            )
        anatomy_name, disease_group_name = mapping_spec[fine_name]
        anatomy_idx = ANATOMY_CLASSES.index(anatomy_name)
        disease_idx = DISEASE_GROUP_CLASSES.index(disease_group_name)
        fine_to_info[fine_name] = FineLabelInfo(
            fine_index=fine_idx,
            fine_name=fine_name,
            anatomy_index=anatomy_idx,
            anatomy_name=anatomy_name,
            disease_group_index=disease_idx,
            disease_group_name=disease_group_name,
        )

    return fine_to_info


FINE_LABEL_MAPPING: Dict[str, FineLabelInfo] = build_fine_label_mapping()


def build_clinical_severity_matrix() -> List[List[float]]:
    """
    Ma trận mức độ nghiêm trọng giữa hai lớp fine-grained.
    Đơn giản hóa:
        - 0.0 nếu cùng lớp
        - 1.0 nếu cùng Anatomy & cùng Disease Group (nhưng khác lớp)
        - 2.0 nếu cùng Anatomy nhưng khác Disease Group
        - 3.0 nếu khác Anatomy
    Có thể tinh chỉnh theo ý kiến bác sĩ.
    """
    n = len(FINE_CLASSES)
    matrix: List[List[float]] = [[0.0 for _ in range(n)] for _ in range(n)]

    for i, fi in enumerate(FINE_CLASSES):
        for j, fj in enumerate(FINE_CLASSES):
            if i == j:
                matrix[i][j] = 0.0
                continue
            info_i = FINE_LABEL_MAPPING[fi]
            info_j = FINE_LABEL_MAPPING[fj]

            if info_i.anatomy_index == info_j.anatomy_index:
                if info_i.disease_group_index == info_j.disease_group_index:
                    matrix[i][j] = 1.0
                else:
                    matrix[i][j] = 2.0
            else:
                matrix[i][j] = 3.0

    return matrix


CLINICAL_SEVERITY_MATRIX: List[List[float]] = build_clinical_severity_matrix()


def get_indices_from_fine_index(fine_index: int) -> Tuple[int, int]:
    """Trả về (anatomy_idx, disease_group_idx) tương ứng với fine_index."""
    fine_name = FINE_CLASSES[fine_index]
    info = FINE_LABEL_MAPPING[fine_name]
    return info.anatomy_index, info.disease_group_index


def is_hierarchy_violation(
    anatomy_pred: int,
    disease_pred: int,
    fine_pred: int,
) -> bool:
    """
    Kiểm tra dự đoán có vi phạm cấu trúc phân cấp không
    (so sánh anatomy/disease suy ra từ fine với anatomy/disease head).
    """
    anat_from_fine, dis_from_fine = get_indices_from_fine_index(fine_pred)
    return anat_from_fine != anatomy_pred or dis_from_fine != disease_pred


def clinical_error_severity(true_fine: int, pred_fine: int) -> float:
    """Trả về mức độ nghiêm trọng của lỗi giữa hai lớp fine-grained."""
    return CLINICAL_SEVERITY_MATRIX[true_fine][pred_fine]



