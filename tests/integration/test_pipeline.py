from pathlib import Path

import pytest
from torch.utils.data import DataLoader

from roofseg.common.data import SizedDataset
from roofseg.pipeline import run_training_pipeline
from roofseg.segmentation.config import Config
from roofseg.segmentation.data import TensorDataset
from roofseg.segmentation.tracking import LocalRestorer, LocalTracker, PathContext


@pytest.mark.smoke
def test_pipeline(
    mock_config: Config,
    mock_dataset: SizedDataset,
    tmp_path: Path
):
    run_training_pipeline(
        config=mock_config,
        tracker_factory=lambda: LocalTracker(PathContext(tmp_path)),
        restorer_factory=lambda: LocalRestorer(PathContext(tmp_path)),
        train_loader_factory=lambda _: DataLoader(TensorDataset(mock_dataset)),
        val_loader_factory=lambda _: DataLoader(TensorDataset(mock_dataset)),
    )
