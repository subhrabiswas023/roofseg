from dataclasses import dataclass
from enum import StrEnum

from roofseg.common.typing import Dataclass


# devices
class DeviceKind(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


# Environment parameters
@dataclass(frozen=True)
class EnvironmentConfig:
    seed: int = 42
    device: str = DeviceKind.CUDA
    input_dir: str = "/kaggle/input"


# Dataset parameters
@dataclass(frozen=True)
class DatasetConfig:
    root_dir: str = "datasets/dhruvpanchal1/inria-rooftop-segmentation-dataset-1024x1024-png"
    train_dir: str = "Arial_images_1024_1024"
    val_dir: str = "Arial_validation_images"
    image_dir: str = "images"
    mask_dir: str = "masks"

    image_height: int = 1024
    image_width: int = 1024

    num_classes: int = 2
    color_threshold: int = 128
    patch_size: int = 256


# Augmentation parameters
@dataclass(frozen=True)
class TransformationConfig:
    normalization_mean: tuple = (0.485, 0.456, 0.406)
    normalization_std: tuple = (0.229, 0.224, 0.225)
    horizontal_flip_probility: float = 0.5
    vertical_flip_probability: float = 0.5


# Model parameters
@dataclass(frozen=True)
class ModelConfig:
    encoder_name: str = "mobilenet_v2"
    encoder_weights: str = "imagenet"


# Loss function parameters
@dataclass(frozen=True)
class CriterionConfig:
    criterion: str = "CombinedLoss"
    loss_alpha: float = 0.5
    l1_lambda: float = 1e-6


# Regularization
@dataclass(frozen=True)
class RegularizationConfig:
    dropout: float = 0.1


# Optimizer parameters
@dataclass(frozen=True)
class OptimizerConfig:
    optimizer: str = "AdamW"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2


# Training parameters
@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 16
    num_epochs: int = 20


@dataclass(frozen=True)
class Config(Dataclass):
    environment: EnvironmentConfig = EnvironmentConfig()
    dataset: DatasetConfig = DatasetConfig()
    transformation: TransformationConfig = TransformationConfig()

    model: ModelConfig = ModelConfig()

    criterion: CriterionConfig = CriterionConfig()
    regularization: RegularizationConfig = RegularizationConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    training: TrainingConfig = TrainingConfig()
