import kornia.augmentation as K
import torch

from roofseg.segmentation.data import to_tensor
from roofseg.segmentation.transforms import SyncedImageMaskTransform


class TestSyncedImageMaskTransform:
    def test_horizontal_flip(self, sample_image, sample_mask):
        image, mask = to_tensor((sample_image, sample_mask))
        
        image = image.unsqueeze(0)
        mask = mask.unsqueeze(0)
        
        transform = SyncedImageMaskTransform(K.RandomHorizontalFlip(p=1.0))

        transformed_image, transformed_mask = transform((image, mask))

        expected_image = torch.flip(image, dims=[-1])
        expected_mask = torch.flip(mask, dims=[-1])

        torch.testing.assert_close(transformed_image, expected_image)
        torch.testing.assert_close(transformed_mask, expected_mask)
