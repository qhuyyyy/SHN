"""
Dataset & DataLoader cho Kvasir_v2 (đánh giá cross-dataset).

Thiết kế tương tự HyperKvasir:
    - Huấn luyện trên CRCCD
    - Đánh giá khả năng tổng quát trên Kvasir_v2

Ý tưởng:
    - Sử dụng tên thư mục để ánh xạ sang các lớp fine-grained trong CRCCD
    - Dựa trên tên thư mục ánh xạ heuristic sang một số lớp fine-grained trong CRCCD
    - Những mẫu không map được sẽ bị bỏ qua.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset

from hierarchy import FINE_LABEL_MAPPING


@dataclass
class KvasirV2Item:
    image_path: str
    fine_name: str


def _map_folder_to_fine(folder_name: str) -> str | None:
    """
    Ánh xạ tên thư mục Kvasir_v2 sang tên lớp fine-grained trong CRCCD.
    """
    folder_l = folder_name.strip().lower()
    
    # Mapping dựa trên tên thư mục
    mapping = {
        "normal-cecum": "CECUM",
        "normal-pylorus": "PYLORUS",
        "normal-z-line": "Z_LINE",
        "polyps": "POLYPS",
        "ulcerative-colitis": "ULCERATIVE_COLITIS",
        "esophagitis": "ESOPHAGITIS",
        "dyed-lifted-polyps": "POLYPS",  # Map về POLYPS
        # "dyed-resection-margins": không có trong CRCCD, bỏ qua
    }
    
    # Kiểm tra exact match trước
    if folder_l in mapping:
        return mapping[folder_l]
    
    # Kiểm tra partial match
    for key, value in mapping.items():
        if key in folder_l or folder_l in key:
            return value
    
    return None


class KvasirV2ImageDataset(Dataset):
    """
    Dataset Kvasir_v2:
        - Đọc ảnh từ các thư mục con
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

        self.items: List[KvasirV2Item] = []

        # Duyệt qua các thư mục con
        for folder_name in os.listdir(root_dir):
            folder_path = os.path.join(root_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue
            
            # Ánh xạ tên thư mục sang fine-grained class
            fine_name = _map_folder_to_fine(folder_name)
            if fine_name is None:
                continue
            if fine_name not in FINE_LABEL_MAPPING:
                continue

            # Tìm thư mục con chứa ảnh (có thể có nested structure)
            actual_image_dir = folder_path
            if os.path.isdir(os.path.join(folder_path, folder_name)):
                # Nested structure: folder_name/folder_name/
                actual_image_dir = os.path.join(folder_path, folder_name)
            
            # Lấy tất cả ảnh trong thư mục
            for filename in os.listdir(actual_image_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')):
                    img_path = os.path.join(actual_image_dir, filename)
                    self.items.append(KvasirV2Item(image_path=img_path, fine_name=fine_name))

        if not self.items:
            raise RuntimeError(
                f"Không tìm thấy mẫu Kvasir_v2 nào ánh xạ được sang CRCCD trong {root_dir}. "
                "Hãy kiểm tra lại _map_folder_to_fine."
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

