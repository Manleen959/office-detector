"""Architecture and gradient checks. No training data or weights required."""
import unittest

import torch

from src.dataset import CLASSES, SIZE
from src.model import INPUT_SIZE, NUM_CLASSES, OfficeNet, PARAMETER_LIMIT, trainable_parameters


class OfficeNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = OfficeNet()

    def test_input_and_parameter_budget(self):
        self.assertEqual(SIZE, INPUT_SIZE)
        self.assertEqual(len(CLASSES), NUM_CLASSES)
        self.assertEqual(trainable_parameters(self.model), 1_830_792)
        self.assertLess(trainable_parameters(self.model), PARAMETER_LIMIT)
        for bad_shape in [(3, 320, 320), (1, 1, 320, 320), (1, 3, 320, 319)]:
            with self.assertRaisesRegex(ValueError, "Expected a batch"):
                self.model(torch.zeros(bad_shape))

    @torch.inference_mode()
    def test_resolution_and_cpu_outputs(self):
        self.model.eval()
        x = torch.randn(1, 3, 320, 320)
        features = x
        expected = [(32, 160), (48, 80), (64, 40), (128, 20), (192, 10)]
        stages = []
        for i, layer in enumerate(self.model.backbone):
            features = layer(features)
            if i % 2 == 0:
                c, h, w = features.shape[1:]
                self.assertEqual(h, w)
                stages.append((c, h))
        self.assertEqual(stages, expected)
        scores, boxes = self.model(x)
        self.assertEqual(scores.shape, (1, 4))
        self.assertEqual(boxes.shape, (1, 4))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue(((0 <= boxes) & (boxes <= 1)).all())
        torch.testing.assert_close(scores, self.model.cls_head(features))
        torch.testing.assert_close(boxes, self.model.box_head(features).sigmoid())
        again = self.model(x)
        torch.testing.assert_close(scores, again[0])
        torch.testing.assert_close(boxes, again[1])

    def test_both_outputs_reach_backbone(self):
        self.model.train()
        scores, boxes = self.model(torch.randn(2, 3, 320, 320))
        self.assertEqual(scores.shape, boxes.shape)
        self.assertEqual(scores.shape, (2, 4))
        first = next(self.model.backbone.parameters())
        for output in (scores, boxes):
            gradient = torch.autograd.grad(output.sum(), first, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        (scores.square().mean() + boxes.square().mean()).backward()
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)


if __name__ == "__main__":
    unittest.main()
