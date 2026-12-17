from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from torch import nn

from roofseg.factories import build_model
from roofseg.segmentation.config import Config, EnvironmentConfig, TrainingConfig
from roofseg.segmentation.data import PatchedDataset, TensorDataset


@pytest.fixture
def sample_image_path(tmp_path, sample_image) -> Path:
    path = tmp_path / "images"
    path.mkdir(exist_ok=True, parents=True)
    path = path / "sample.png"

    Image.fromarray(sample_image, mode="RGB").save(path)

    return path


@pytest.fixture
def sample_mask_path(tmp_path, sample_mask) -> Path:
    path = tmp_path / "masks"
    path.mkdir(exist_ok=True, parents=True)
    path = path / "sample.png"

    Image.fromarray(sample_mask, mode="L").save(path)

    return path


# Some data


@pytest.fixture(scope="session")
def sample_image():
    # Distinct pixel values make crop and alignment errors observable.
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(64)[None, :] * 4
    image[:, :, 1] = np.arange(64)[:, None] * 4

    return image


@pytest.fixture(scope="session")
def sample_mask():
    # Rooftop region: rows [2, 6), columns [1, 5).
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[2:6, 1:5] = 255

    return mask


@pytest.fixture
def patched_dataset(sample_image_path, sample_mask_path, sample_image):
    h, w, _ = sample_image.shape

    return PatchedDataset(
        image_paths=[sample_image_path],
        get_mask_path_from_image_path=lambda _: sample_mask_path,
        image_width=h,
        image_height=w,
        patch_size=32,
    )


@pytest.fixture
def patched_tensor_dataset(patched_dataset):
    return TensorDataset(patched_dataset)


@pytest.fixture(scope="session")
def mock_config() -> Config:
    return Config(
        environment=EnvironmentConfig(device="cpu"),
        training=TrainingConfig(batch_size=2, num_epochs=1),
    )


# NOTE: Stale model and optimizer are used to save time because there is no test for the parameter values


@pytest.fixture(scope="session")
def mock_model(mock_config) -> nn.Module:
    return build_model(mock_config)
