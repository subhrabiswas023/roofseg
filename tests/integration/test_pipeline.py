from pathlib import Path

import pytest

from roofseg.common.data import SizedDataset
from roofseg.pipeline import run_training_pipeline
from roofseg.segmentation.config import Config
from roofseg.segmentation.tracking import LocalRestorer, LocalTracker, PathContext
from roofseg.segmentation.typing import PairedTensor


@pytest.mark.smoke
def test_pipeline(
    mock_config: Config,
    patched_tensor_dataset: SizedDataset[PairedTensor],
    tmp_path: Path
):
    run_training_pipeline(
        config=mock_config,
        tracker_factory=lambda: LocalTracker(PathContext(tmp_path)),
        restorer_factory=lambda: LocalRestorer(PathContext(tmp_path)),
        train_dataset_factory=lambda _: patched_tensor_dataset,
        val_dataset_factory=lambda _: patched_tensor_dataset,
    )
