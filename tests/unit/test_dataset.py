import numpy as np
import pytest
import torch

from roofseg.common.data import get_indices, patchify
from roofseg.segmentation.data import (
    PatchedDataset,
    TensorDataset,
    to_tensor,
)


def test_dataset_length_matches_patch_count(patched_dataset):
    assert len(patched_dataset) == 4


def test_patch_extraction_preserves_image_and_mask_alignment(
    patched_dataset,
    sample_image,
    sample_mask
):
    # Index 0 corresponds to top-left patch.
    actual_image, actual_mask = patched_dataset[0]
    
    patch_size = patched_dataset.patch_size

    np.testing.assert_array_equal(actual_image, sample_image[:patch_size, :patch_size].astype(np.float32))
    np.testing.assert_array_equal(actual_mask, (sample_mask[:patch_size, :patch_size] > 128).astype(np.int64))


def test_patch_indices_cover_expected_regions(patched_dataset: PatchedDataset, sample_mask):
    patch_size = patched_dataset.patch_size

    for index in range(len(patched_dataset)):
        row_idx, col_idx = divmod(index, 2)
        row = row_idx * patch_size
        col = col_idx * patch_size

        expected_mask = (
            sample_mask[
                row : row + patch_size,
                col : col + patch_size,
            ] > patched_dataset.color_threshold
        )

        _, actual_mask = patched_dataset[index]

        assert np.count_nonzero(actual_mask == 1) == np.count_nonzero(
            expected_mask
        )


def test_mask_is_binary_and_uses_expected_dtype(patched_dataset):
    for index in range(len(patched_dataset)):
        _, mask = patched_dataset[index]

        assert mask.dtype == np.int64
        assert set(np.unique(mask)).issubset({0, 1})


def test_rooftop_labels_are_not_discarded(patched_dataset, sample_mask):
    expected_positive = np.count_nonzero(sample_mask > patched_dataset.color_threshold)
    expected_negative = np.count_nonzero(sample_mask <= patched_dataset.color_threshold)

    actual_masks = [
        patched_dataset[index][1]
        for index in range(len(patched_dataset))
    ]

    actual_positive = sum(np.count_nonzero(mask == 1) for mask in actual_masks)
    actual_negative = sum(np.count_nonzero(mask == 0) for mask in actual_masks)

    assert actual_positive == expected_positive
    assert actual_negative == expected_negative


def test_tensor_conversion_preserves_layout_and_labels(
    sample_image,
    sample_mask
):

    image_tensor, mask_tensor = to_tensor(
        (
            sample_image.astype(np.float32),
            (sample_mask > 128).astype(np.int64),
        )
    )

    h, w, c = sample_image.shape
    assert image_tensor.shape == (c, h, w)
    assert image_tensor.dtype == torch.float32

    assert mask_tensor.shape == sample_mask.shape
    assert mask_tensor.dtype == torch.long

    torch.testing.assert_close(
        image_tensor,
        torch.from_numpy(sample_image.astype(np.float32)).permute(2, 0, 1),
    )

    torch.testing.assert_close(
        mask_tensor,
        torch.from_numpy((sample_mask > 128).astype(np.int64)),
    )


def test_tensor_dataset_preserves_sample_semantics(patched_dataset):
    tensor_dataset = TensorDataset(patched_dataset)

    assert len(tensor_dataset) == len(patched_dataset)

    image, mask = tensor_dataset[0]
    expected_image, expected_mask = patched_dataset[0]

    torch.testing.assert_close(
        image,
        torch.from_numpy(expected_image).permute(2, 0, 1),
    )
    torch.testing.assert_close(
        mask,
        torch.from_numpy(expected_mask),
    )


@pytest.mark.parametrize(
    "idx, expected",
    [
        (0, (0, 0, 0)),
        (3, (0, 0, 3)),
        (4, (0, 1, 0)),
        (11, (0, 2, 3)),
        (12, (0, 3, 0)),
        (25, (1, 2, 1)),
    ],
)
def test_get_indices_valid(idx, expected):
    assert get_indices(idx, patches_per_image=16, patches_per_row=4) == expected


@pytest.mark.parametrize(
    "idx, expected",
    [
        (7, (0, 1, 2)),
        (14, (0, 2, 4)),
        (15, (1, 0, 0)),
        (29, (1, 2, 4)),
    ],
)
def test_get_indices_rectangular(idx, expected):
    assert get_indices(idx, patches_per_image=15, patches_per_row=5) == expected


@pytest.mark.parametrize(
    "row_idx, col_idx, expected",
    [
        (0, 0, np.array([[0, 1], [4, 5]])),
        (0, 1, np.array([[2, 3], [6, 7]])),
        (1, 0, np.array([[8, 9], [12, 13]])),
        (1, 1, np.array([[10, 11], [14, 15]])),
    ],
)
def test_patchify(row_idx, col_idx, expected):
    image = np.arange(16).reshape(4, 4)
    patch_size = 2

    patch = patchify(image, patch_size, row_idx, col_idx)
    assert np.array_equal(patch, expected)
