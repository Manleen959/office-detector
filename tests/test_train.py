"""Step 11 training checks using small tensors and no private data."""
import unittest

import torch
from torch.utils.data import TensorDataset

from src.train import detection_loss, iou_giou, make_loader, run_epoch, to_xyxy


class TrainingTests(unittest.TestCase):
    def test_center_and_size_to_corners(self):
        boxes = torch.tensor([[.5, .25, .5, .5], [.25, .5, .25, .25]])
        expected = torch.tensor([[.25, 0., .75, .5], [.125, .375, .375, .625]])
        torch.testing.assert_close(to_xyxy(boxes), expected)

    def test_identical_overlapping_and_disjoint_boxes(self):
        boxes = torch.tensor([[0., 0., 1., 1.]]).repeat(3, 1)
        targets = torch.tensor([[0., 0., 1., 1.], [.5, 0., 1.5, 1.], [2., 0., 3., 1.]])
        iou, giou = iou_giou(boxes, targets)
        torch.testing.assert_close(iou, torch.tensor([1., 1/3, 0.]))
        torch.testing.assert_close(giou, torch.tensor([1., 1/3, -1/3]))

    def test_loss_can_update_both_heads_without_overlap(self):
        logits = torch.zeros(1, 4, requires_grad=True)
        boxes = torch.tensor([[.2, .2, .1, .1]], requires_grad=True)
        target = torch.tensor([[.8, .8, .2, .2]])
        loss, iou = detection_loss(logits, boxes, torch.tensor([3]), target)
        self.assertEqual(iou.item(), 0)
        loss.backward()
        for result in (logits, boxes):
            self.assertTrue(torch.isfinite(result.grad).all())
            self.assertGreater(result.grad.abs().sum().item(), 0)

    def test_same_shuffle_and_full_last_batch_coverage(self):
        def epoch():
            return [batch.tolist() for batch in make_loader(list(range(28)), True)]
        batches = epoch()
        self.assertEqual(batches, epoch())
        self.assertEqual([len(b) for b in batches], [8, 8, 8, 4])
        self.assertEqual(sorted(i for b in batches for i in b), list(range(28)))

    def test_validation_weights_each_image_equally(self):
        class FixedModel(torch.nn.Module):
            def forward(self, images):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("Validation must disable training and gradients.")
                return torch.zeros(len(images), 4), torch.full((len(images), 4), .5)

        images = torch.zeros(3, 3, 2, 2)
        labels = torch.tensor([0, 0, 1])
        targets = torch.full((3, 4), .5)
        targets[-1] = torch.tensor([.1, .1, .1, .1])
        data = TensorDataset(images, labels, targets)
        uneven = run_epoch(FixedModel(), make_loader(data, False, 2), "cpu")
        single = run_epoch(FixedModel(), make_loader(data, False, 3), "cpu")
        self.assertAlmostEqual(uneven[0], single[0], places=5)
        self.assertAlmostEqual(uneven[1], 2/3)
        self.assertAlmostEqual(uneven[2], 2/3)


if __name__ == "__main__":
    unittest.main()
