"""
Dataset & DataLoader cho HyperKvasir (đánh giá cross-dataset).

Thiết kế bám sát README:
    - Huấn luyện trên CRCCD
    - Đánh giá khả năng tổng quát trên HyperKvasir

Ý tưởng:
    - Sử dụng file `image-labels.csv` để tìm đường dẫn ảnh và nhãn.
    - Dựa trên (Organ, Finding, Classification) ánh xạ heuristic sang
      một số lớp fine-grained trong CRCCD (FINE_CLASSES), ví dụ:
        * cecum         -> CECUM
        * pylorus       -> PYLORUS
        * z-line        -> Z_LINE
        * polyp         -> POLYPS
        * ulcerative colitis -> ULCERATIVE_COLITIS
    - Những mẫu không map được sẽ bị bỏ qua.

Như vậy ta có thể dùng lại:
    - FINE_LABEL_MAPPING để suy ra Anatomy / Disease Group
    - Các metrics: accuracy, HVR, Clinical Error Severity.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Callable, List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset

from hierarchy import FINE_LABEL_MAPPING


@dataclass
class HyperKvasirItem:
    image_path: str
    fine_name: str


def _map_finding_to_fine(organ: str, finding: str, classification: str) -> str | None:
    """
    Ánh xạ (Organ, Finding, Classification) sang tên lớp fine-grained trong CRCCD.
    Dùng heuristic đơn giản dựa trên từ khóa, có thể tinh chỉnh thêm khi cần.
    """
    organ_l = organ.strip().lower()
    finding_l = finding.strip().lower()
    class_l = classification.strip().lower()

    # Một số rule cơ bản
    if "cecum" in finding_l:
        return "CECUM"
    if "sigmoid" in finding_l or "sigmo" in finding_l:
        return "CASIGMOID_COLON"

    if "pylorus" in finding_l:
        return "PYLORUS"
    if "z-line" in finding_l or "z line" in finding_l or "zline" in finding_l:
        return "Z_LINE"

    if "polyp" in finding_l or "polyp" in class_l:
        return "POLYPS"

    # Ulcerative colitis có thể có nhiều grade, nhưng đều map về ULCERATIVE_COLITIS
    if "ulcerative" in finding_l and "colitis" in finding_l:
        return "ULCERATIVE_COLITIS"
    if "ulcerative" in class_l and "colitis" in class_l:
        return "ULCERATIVE_COLITIS"

    # Có thể bổ sung thêm các rule khác nếu cần
    return None


class HyperKvasirImageDataset(Dataset):
    """
    Dataset HyperKvasir:
        - Đọc file image-labels.csv
        - Map một phần các mẫu sang lớp fine-grained CRCCD (nếu có).

    Trả về:
        - image: Tensor [C, H, W]
        - targets: dict với các key:
            * "fine": long
            * "anatomy": long
            * "disease_group": long
    """

    def __init__(
        self,
        root_dir: str,
        transform: Callable | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.transform = transform

        csv_path = os.path.join(root_dir, "image-labels.csv")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Không tìm thấy file: {csv_path}")

        self.items: List[HyperKvasirItem] = []

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                video_id = row["Video file"]
                organ = row["Organ"]
                finding = row["Finding"]
                classification = row["Classification"]

                fine_name = _map_finding_to_fine(organ, finding, classification)
                if fine_name is None:
                    continue
                if fine_name not in FINE_LABEL_MAPPING:
                    continue

                # Xác định đường dẫn folder theo Organ + Classification + Finding
                organ_root = "lower-gi-tract" if organ.strip().lower().startswith("lower") else "upper-gi-tract"
                # classification đã là tên thư mục con (anatomical-landmarks, pathological-findings, ...)
                sub_dir = classification.strip().lower()
                # finding là tên thư mục con trong sub_dir (cecum, polyps, pylorus, z-line, ...)
                finding_dir = finding.strip().lower()
                base_dir = os.path.join(root_dir, organ_root, sub_dir)
                
                # Thử tìm ảnh: đầu tiên ở đường dẫn chính xác, sau đó quét các thư mục con
                img_path = None
                
                # Cách 1: Đường dẫn chính xác finding_dir/{video_id}.jpg
                cand_dir = os.path.join(base_dir, finding_dir)
                if os.path.isdir(cand_dir):
                    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".JPEG"):
                        cand = os.path.join(cand_dir, f"{video_id}{ext}")
                        if os.path.isfile(cand):
                            img_path = cand
                            break
                
                # Cách 2: Nếu không tìm thấy, quét tất cả thư mục con trong sub_dir
                if img_path is None and os.path.isdir(base_dir):
                    for subfolder in os.listdir(base_dir):
                        subfolder_path = os.path.join(base_dir, subfolder)
                        if not os.path.isdir(subfolder_path):
                            continue
                        # Kiểm tra xem tên thư mục có chứa finding không (cho trường hợp ulcerative-colitis-grade-X)
                        if finding_dir in subfolder.lower():
                            for ext in (".jpg", ".png", ".jpeg", ".JPG", ".JPEG"):
                                cand = os.path.join(subfolder_path, f"{video_id}{ext}")
                                if os.path.isfile(cand):
                                    img_path = cand
                                    break
                        if img_path:
                            break
                
                if img_path is None:
                    continue

                self.items.append(HyperKvasirItem(image_path=img_path, fine_name=fine_name))

        if not self.items:
            raise RuntimeError(
                f"Không tìm thấy mẫu HyperKvasir nào ánh xạ được sang CRCCD trong {root_dir}. "
                "Hãy kiểm tra lại _map_finding_to_fine."
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        item = self.items[idx]
        img = Image.open(item.image_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        info = FINE_LABEL_MAPPING[item.fine_name]

        targets = {
            "fine": torch.tensor(info.fine_index, dtype=torch.long),
            "anatomy": torch.tensor(info.anatomy_index, dtype=torch.long),
            "disease_group": torch.tensor(info.disease_group_index, dtype=torch.long),
        }
        return img, targets



