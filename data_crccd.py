from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset

from hierarchy import FINE_CLASSES, FINE_LABEL_MAPPING


@dataclass
class CRCCDItem:
    image_path: str
    fine_index: int
    fine_name: str


class CRCCDImageDataset(Dataset):
    """
    Dataset CRCCD: trả về
        - image: Tensor [C, H, W]
        - targets: dict với các key:
            * "fine": long
            * "anatomy": long
            * "disease_group": long
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "Train",
        transform: Callable | None = None,
    ) -> None:
        super().__init__()
        # Normalize path để xử lý cả Unix và Windows paths
        # Chuyển forward slashes thành backslashes trên Windows nếu cần
        if os.name == 'nt' and '/' in root_dir and not root_dir.startswith('\\\\'):
            # Trên Windows, normalize Unix-style paths
            normalized = root_dir.replace('/', os.sep)
            root_path = Path(normalized)
        else:
            root_path = Path(root_dir)
        
        # Resolve path nếu có thể (không resolve nếu path không tồn tại)
        try:
            root_path = root_path.resolve()
        except (OSError, RuntimeError):
            pass  # Giữ nguyên path nếu không resolve được
        
        self.root_dir = str(root_path)
        self.split = split
        self.transform = transform

        split_dir = root_path / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục: {split_dir}")

        self.items: List[CRCCDItem] = []
        for fine_name in sorted(os.listdir(str(split_dir))):
            fine_path = split_dir / fine_name
            if not fine_path.is_dir():
                continue
            if fine_name not in FINE_LABEL_MAPPING:
                raise ValueError(
                    f"Thư mục {fine_name} không nằm trong danh sách FINE_CLASSES. "
                    "Hãy kiểm tra lại hierarchy.FINE_CLASSES."
                )
            fine_idx = FINE_LABEL_MAPPING[fine_name].fine_index
            for fname in os.listdir(str(fine_path)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = fine_path / fname
                self.items.append(CRCCDItem(str(img_path), fine_idx, fine_name))

        if not self.items:
            raise RuntimeError(f"Không tìm thấy ảnh trong {split_dir}")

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



