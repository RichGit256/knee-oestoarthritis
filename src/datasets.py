"""PyTorch Dataset, transforms, and reproducible DataLoader builders for KOA grading."""

from __future__ import annotations

import random
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src.preprocessing import KOAPreprocessingTransform

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class KOADataset(Dataset):
    """PyTorch Dataset for Kellgren–Lawrence (KL) knee radiograph classification."""

    def __init__(
        self,
        records_df: pd.DataFrame,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        use_preprocessing: bool = False,
        preprocess_kwargs: dict[str, Any] | None = None,
        image_size: tuple[int, int] = (224, 224),
        convert_to_rgb: bool = True,
        minority_transform: Callable[[Image.Image], Image.Image] | None = None,
        minority_grades: tuple[int, ...] = (),
    ) -> None:
        """Initialise KOA dataset from indexed dataframe records."""
        if not {"path", "grade"}.issubset(records_df.columns):
            raise ValueError("records_df must contain 'path' and 'grade' columns.")

        self.records_df = records_df.reset_index(drop=True)
        self.paths: list[str] = self.records_df["path"].astype(str).tolist()
        self.labels: list[int] = self.records_df["grade"].astype(int).tolist()
        self.convert_to_rgb = convert_to_rgb
        self.minority_transform = minority_transform
        self.minority_grades = frozenset(minority_grades)

        if transform is not None:
            self.transform = transform
        else:
            self.transform = build_transforms(
                split="eval",
                image_size=image_size,
                use_preprocessing=use_preprocessing,
                augment=False,
                preprocess_kwargs=preprocess_kwargs,
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        mode = "RGB" if self.convert_to_rgb else "L"
        label_int = self.labels[index]
        with Image.open(self.paths[index]) as img:
            pil_img = img.convert(mode)
        if self.minority_transform is not None and label_int in self.minority_grades:
            pil_img = self.minority_transform(pil_img)
        tensor_img = self.transform(pil_img)
        label = torch.tensor(label_int, dtype=torch.long)
        return tensor_img, label


def build_transforms(
    split: str,
    image_size: int | tuple[int, int] = 224,
    use_preprocessing: bool = False,
    augment: bool = True,
    preprocess_kwargs: dict[str, Any] | None = None,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> transforms.Compose:
    """Build baseline or domain-preprocessed torchvision transform pipelines."""
    if isinstance(image_size, int):
        size_tuple = (image_size, image_size)
    else:
        size_tuple = image_size

    ops: list[Callable[..., Any]] = []
    if use_preprocessing:
        ops.append(
            KOAPreprocessingTransform(
                target_size=size_tuple,
                **(preprocess_kwargs or {}),
            )
        )
    else:
        ops.append(transforms.Resize((size_tuple[1], size_tuple[0])))

    if split == "train" and augment:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.append(transforms.RandomRotation(degrees=10))

    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


def _build_weighted_sampler(
    labels: list[int],
    power: float = 0.5,
    generator: torch.Generator | None = None,
) -> WeightedRandomSampler:
    """Create a smoothed inverse-frequency WeightedRandomSampler for training data."""
    label_arr = np.asarray(labels, dtype=int)
    classes, counts = np.unique(label_arr, return_counts=True)
    class_weights = {
        int(cls): (len(label_arr) / (len(classes) * float(cnt))) ** power
        for cls, cnt in zip(classes, counts)
    }
    sample_weights = torch.tensor(
        [class_weights[int(lbl)] for lbl in label_arr],
        dtype=torch.double,
    )
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )


def _seed_worker(worker_id: int) -> None:
    """Ensure deterministic NumPy and Python RNG state in DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    records_df: pd.DataFrame,
    batch_size: int = 32,
    image_size: int | tuple[int, int] = 224,
    use_preprocessing: bool = False,
    augment_train: bool = True,
    preprocess_kwargs: dict[str, Any] | None = None,
    use_weighted_sampler: bool = False,
    sampler_power: float = 0.5,
    minority_augment_grades: tuple[int, ...] = (),
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> dict[str, DataLoader]:
    """Create reproducible train, validation, and test PyTorch DataLoaders."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    minority_pil_aug = (
        transforms.Compose(
            [
                transforms.RandomAffine(degrees=0, translate=(0.04, 0.04)),
                transforms.ColorJitter(brightness=0.08, contrast=0.08),
            ]
        )
        if minority_augment_grades
        else None
    )

    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        split_df = records_df[records_df["split"] == split].reset_index(drop=True)
        if split_df.empty:
            raise ValueError(f"No records found for split '{split}'.")

        transform = build_transforms(
            split=split,
            image_size=image_size,
            use_preprocessing=use_preprocessing,
            augment=(augment_train and split == "train"),
            preprocess_kwargs=preprocess_kwargs,
        )
        dataset = KOADataset(
            records_df=split_df,
            transform=transform,
            use_preprocessing=use_preprocessing,
            preprocess_kwargs=preprocess_kwargs,
            convert_to_rgb=True,
            minority_transform=minority_pil_aug if split == "train" else None,
            minority_grades=minority_augment_grades if split == "train" else (),
        )

        sampler = None
        shuffle = split == "train"
        if split == "train" and use_weighted_sampler:
            sampler = _build_weighted_sampler(
                dataset.labels,
                power=sampler_power,
                generator=generator,
            )
            shuffle = False

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            generator=generator if shuffle else None,
        )

    return loaders
