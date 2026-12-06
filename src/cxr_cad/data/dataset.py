"""Image preprocessing for NIH ChestX-ray14."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from cxr_cad.constants import DISEASES, IMAGENET_MEAN, IMAGENET_STD
from cxr_cad.data.manifests import SPLIT_COLUMNS


class CXR14Dataset(Dataset):
    """Load normalized three-channel images and binary targets in DISEASES order.

    The input image keeps its original dimensions. Enable CLAHE only for
    images that have not already been contrast enhanced.
    """

    def __init__(
        self,
        csv_path,
        image_dir,
        use_clahe=False,
        clahe_clip_limit=2.0,
        clahe_grid_size=(8, 8),
    ):
        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir)

        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size

        self.df = pd.read_csv(self.csv_path)

        missing_columns = [column for column in SPLIT_COLUMNS if column not in self.df]
        if missing_columns:
            raise ValueError(f"Missing columns in CSV: {missing_columns}")

        self.image_names = self.df["Image Index"].astype(str).tolist()

        self.labels = self.df[DISEASES].to_numpy(dtype=np.float32)

        if not np.isfinite(self.labels).all():
            raise ValueError("Invalid values found in labels.")

        if not np.isin(self.labels, [0.0, 1.0]).all():
            raise ValueError("Labels must contain only 0 and 1.")

        # Each DataLoader worker creates its own OpenCV instance on first use.
        self.clahe = None

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=IMAGENET_MEAN,
                    std=IMAGENET_STD,
                ),
            ]
        )

    def __len__(self):
        return len(self.image_names)

    def _get_or_create_clahe(self):
        if self.clahe is None:
            self.clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_grid_size,
            )

        return self.clahe

    def __getitem__(self, index):

        image_path = self.image_dir / self.image_names[index]
        with Image.open(image_path) as image:
            grayscale = image.convert("L")

        if self.use_clahe:
            enhanced_pixels = self._get_or_create_clahe().apply(
                np.asarray(grayscale, dtype=np.uint8)
            )
            grayscale = Image.fromarray(enhanced_pixels)

        image_tensor = self.transform(grayscale.convert("RGB"))
        label_tensor = torch.from_numpy(self.labels[index].copy())
        return image_tensor, label_tensor
