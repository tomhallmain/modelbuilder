"""
PyTorch data loading utilities for image classification.

This module provides data loaders and transforms for PyTorch training.
"""

import math
import random

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple, Optional

from mb.data.media_utils import open_rgb_tolerating_truncation
from mb.models.preprocessing import DEFAULT_PREPROCESSING, PreprocessingSpec
from mb.models.types import ResizeMode

if TYPE_CHECKING:
    from mb.data.label_schema import LabelSchema
from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)

# Unreadable files in a row before loading gives up; past this the data itself is broken.
_MAX_LOAD_ATTEMPTS = 10
# Bits in ImageFolderDataset._reported: which problem with a sample was already logged.
_REPORTED_TRUNCATED = 1
_REPORTED_UNREADABLE = 2


class ImageFolderDataset(Dataset):
    """
    Custom dataset for loading images from a folder structure.
    
    Expected structure:
        root/
            class1/
                img1.jpg
                img2.jpg
            class2/
                img1.jpg
    """
    
    def __init__(
        self,
        root: Path,
        transform: Optional[transforms.Compose] = None,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    ):
        """
        Initialize the dataset.
        
        Args:
            root: Root directory containing class subdirectories
            transform: Optional transform to apply to images
            extensions: Image file extensions to include
        """
        self.root = Path(root)
        self.transform = transform
        self.extensions = extensions
        
        # Find all images and their labels
        self.samples = []
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        for class_name in self.classes:
            class_dir = self.root / class_name
            for ext in self.extensions:
                # Case-insensitive search
                self.samples.extend([
                    (img_path, self.class_to_idx[class_name])
                    for img_path in class_dir.glob(f'*{ext}')
                    if img_path.is_file()
                ])
                self.samples.extend([
                    (img_path, self.class_to_idx[class_name])
                    for img_path in class_dir.glob(f'*{ext.upper()}')
                    if img_path.is_file()
                ])
        
        # Remove duplicates (case-insensitive matching)
        seen = set()
        unique_samples = []
        for img_path, label in self.samples:
            if img_path not in seen:
                seen.add(img_path)
                unique_samples.append((img_path, label))
        self.samples = unique_samples
        
        if len(self.samples) == 0:
            logger.warning(_("No images found in {root}").format(root=root))

        # A damaged file stays damaged, so each problem is logged once per dataset and
        # repeats are not logged. The flags live in shared memory so that DataLoader workers,
        # which are separate processes, see each other's reports and keep them across epochs.
        self._reported = torch.zeros(len(self.samples), dtype=torch.uint8).share_memory_()

    def _first_report(self, idx: int, flag: int) -> bool:
        """Mark *flag* as reported for sample *idx*; True if it was not already."""
        current = int(self._reported[idx])
        if current & flag:
            return False
        self._reported[idx] = current | flag
        return True
    
    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.

        Args:
            idx: Sample index

        Returns:
            Tuple of (image tensor, label)
        """
        image, used_idx = self._load_image(idx)
        return image, self.samples[used_idx][1]

    def _load_image(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Transformed image for sample *idx*, and the index of the sample actually loaded.

        A truncated file is decoded as far as its data goes. A file that cannot be decoded
        at all is replaced by a randomly chosen other sample, whose index is returned so the
        caller takes that sample's target: any synthetic stand-in image would be learned as
        an example of its label.
        """
        tried: List[int] = []
        while len(tried) < _MAX_LOAD_ATTEMPTS:
            img_path, _label = self.samples[idx]
            tried.append(idx)
            try:
                image, truncated = open_rgb_tolerating_truncation(img_path)
                if truncated and self._first_report(idx, _REPORTED_TRUNCATED):
                    logger.warning(
                        _("Image {img_path} is truncated; using the part that could be "
                          "decoded (reported once per run)").format(img_path=img_path))
                if self.transform:
                    image = self.transform(image)
                return image, idx
            except Exception as e:
                if self._first_report(idx, _REPORTED_UNREADABLE):
                    logger.error(
                        _("Error loading image {img_path}, using another image in its place "
                          "(reported once per run): {e}").format(img_path=img_path, e=e))
                idx = random.randrange(len(self.samples))
        raise RuntimeError(
            _("Could not load any of {n} images in a row: {paths}").format(
                n=len(tried), paths=", ".join(str(self.samples[i][0]) for i in tried)))


class MultiLabelImageFolderDataset(ImageFolderDataset):
    """
    Folder dataset whose targets are multi-hot vectors rather than class indices.

    The folder an image sits in is its primary label; the manifest adds any others. Image
    loading, extension handling, and the unreadable-file substitution are inherited — only
    the target differs.
    """

    def __init__(
        self,
        root: Path,
        schema: "LabelSchema",
        manifest: Optional[Dict[str, List[str]]] = None,
        *,
        manifest_root: Optional[Path] = None,
        transform: Optional[transforms.Compose] = None,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff'),
    ):
        """
        Args:
            root: Split directory (``train`` or ``test``) holding the class folders.
            schema: Ordered label set; fixes the output index of every label.
            manifest: Extra labels keyed by path relative to *manifest_root*.
            manifest_root: Base the manifest's keys are relative to. Defaults to *root*'s
                parent, which is the dataset directory holding both splits.
        """
        super().__init__(root, transform=transform, extensions=extensions)
        from mb.data.label_schema import labels_for_sample, report_unresolved_manifest_entries

        self.schema = schema
        self.manifest = dict(manifest or {})
        self.manifest_root = Path(manifest_root) if manifest_root is not None else self.root.parent
        # Entries keyed to a path that no longer exists apply to nothing, which is otherwise
        # indistinguishable from an image simply having no extra labels.
        report_unresolved_manifest_entries(self.manifest, self.manifest_root)

        # Targets are resolved once here rather than per __getitem__ so that a label outside
        # the schema fails at construction, not partway through the first epoch.
        self.targets: List[List[float]] = []
        for img_path, class_idx in self.samples:
            primary = self.classes[class_idx]
            try:
                rel = Path(img_path).relative_to(self.manifest_root).as_posix()
            except ValueError:
                rel = Path(img_path).name
            names = labels_for_sample(rel, primary, self.manifest)
            self.targets.append(schema.multi_hot(names))

    def label_positive_counts(self) -> List[int]:
        """Per-label positive counts across the split, for loss weighting."""
        counts = [0] * self.schema.num_labels
        for vector in self.targets:
            for index, value in enumerate(vector):
                if value > 0:
                    counts[index] += 1
        return counts

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the image and its multi-hot target vector."""
        image, used_idx = self._load_image(idx)
        return image, torch.tensor(self.targets[used_idx], dtype=torch.float32)


def _fit_transforms(image_size: int, spec: PreprocessingSpec) -> List[object]:
    """
    The steps that bring a source image to *image_size*, per the spec's resize policy.

    Shared by the train and validation builders so the two cannot diverge — evaluating a
    model with a different geometry than it was trained on is silent, not an error.
    """
    if spec.resize_mode == ResizeMode.SHORTEST_EDGE_CROP:
        # transforms.Resize with a single int scales the shortest edge and keeps the aspect
        # ratio; the pair form squashes. The distinction is the whole point of this branch.
        return [
            transforms.Resize(spec.resize_target_for(image_size)),
            transforms.CenterCrop(image_size),
        ]
    return [transforms.Resize((image_size, image_size))]


def get_train_transforms(
    image_size: int = 224,
    *,
    preprocessing: Optional[PreprocessingSpec] = None,
) -> transforms.Compose:
    """
    Get training data transforms with augmentation.

    Args:
        image_size: Target image size (assumes square)
        preprocessing: Normalization contract for the backbone being trained. Defaults to
            ImageNet statistics, which is what every torchvision backbone expects.

    Returns:
        Compose transform for training
    """
    spec = preprocessing or DEFAULT_PREPROCESSING
    return transforms.Compose([
        *_fit_transforms(image_size, spec),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=list(spec.normalize_mean), std=list(spec.normalize_std))
    ])


def get_val_transforms(
    image_size: int = 224,
    *,
    preprocessing: Optional[PreprocessingSpec] = None,
) -> transforms.Compose:
    """
    Get validation/test data transforms (no augmentation).

    Args:
        image_size: Target image size (assumes square)
        preprocessing: Normalization contract for the backbone being evaluated. Must match
            what training used, or scores are measured on a different input distribution
            than the model was fitted on.

    Returns:
        Compose transform for validation
    """
    spec = preprocessing or DEFAULT_PREPROCESSING
    return transforms.Compose([
        *_fit_transforms(image_size, spec),
        transforms.ToTensor(),
        transforms.Normalize(mean=list(spec.normalize_mean), std=list(spec.normalize_std))
    ])


def _worker_count(requested: int, num_samples: int, batch_size: int) -> int:
    """*requested* workers, capped at the number of batches: a worker loads whole batches."""
    return min(requested, math.ceil(num_samples / batch_size))


def create_data_loaders(
    train_dir: Path,
    val_dir: Path,
    batch_size: int,
    image_size: int = 224,
    num_workers: int = 0,
    pin_memory: bool = True,
    preprocessing: Optional[PreprocessingSpec] = None,
    label_schema: Optional["LabelSchema"] = None,
    label_manifest: Optional[Dict[str, List[str]]] = None,
    manifest_root: Optional[Path] = None,
    **kwargs
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch data loaders for training and validation.

    Args:
        train_dir: Path to training data directory
        val_dir: Path to validation/test data directory
        batch_size: Batch size for data loading
        image_size: Target image size (assumes square)
        num_workers: Number of worker processes per loader, capped at its batch count
        pin_memory: Whether to pin memory for faster GPU transfer
        preprocessing: Normalization contract for the backbone (default: ImageNet)
        label_schema: When given, build multi-label datasets with multi-hot targets over
            this schema. Omitted means single-label targets from the folder layout.
        label_manifest: Extra per-image labels, keyed relative to *manifest_root*
        manifest_root: Base for the manifest's keys (default: each split's parent)

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create datasets
    if label_schema is not None:
        train_dataset: Dataset = MultiLabelImageFolderDataset(
            root=train_dir,
            schema=label_schema,
            manifest=label_manifest,
            manifest_root=manifest_root,
            transform=get_train_transforms(image_size, preprocessing=preprocessing),
        )
        val_dataset: Dataset = MultiLabelImageFolderDataset(
            root=val_dir,
            schema=label_schema,
            manifest=label_manifest,
            manifest_root=manifest_root,
            transform=get_val_transforms(image_size, preprocessing=preprocessing),
        )
    else:
        train_dataset = ImageFolderDataset(
            root=train_dir,
            transform=get_train_transforms(image_size, preprocessing=preprocessing)
        )

        val_dataset = ImageFolderDataset(
            root=val_dir,
            transform=get_val_transforms(image_size, preprocessing=preprocessing)
        )
    
    # Verify classes match
    if train_dataset.classes != val_dataset.classes:
        logger.warning(
            _(
                "Class mismatch: train={train_classes}, val={val_classes}"
            ).format(train_classes=train_dataset.classes, val_classes=val_dataset.classes)
        )
    
    # Workers stay alive between epochs: on Windows each one is a spawned process that
    # re-imports the package, which takes seconds per worker at every epoch start.
    train_workers = _worker_count(num_workers, len(train_dataset), batch_size)
    val_workers = _worker_count(num_workers, len(val_dataset), batch_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=train_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=train_workers > 0,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=val_workers > 0,
    )
    
    logger.info(_("Created data loaders:"))
    logger.info(
        _(
            "  Train: {n_train_dataset} samples, {n_train_loader} batches"
        ).format(n_train_dataset=len(train_dataset), n_train_loader=len(train_loader)))
    logger.info(
        _(
            "  Val: {n_val_dataset} samples, {n_val_loader} batches"
        ).format(n_val_dataset=len(val_dataset), n_val_loader=len(val_loader)))
    logger.info(_("  Classes: {classes}").format(classes=train_dataset.classes))
    
    return train_loader, val_loader
