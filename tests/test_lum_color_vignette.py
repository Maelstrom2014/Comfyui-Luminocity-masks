import importlib.util
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
package = types.ModuleType("maelstrom_vignette_test")
package.__path__ = [str(root)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".lum_masks_node", root / "lum_masks_node.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class VignetteTest(unittest.TestCase):
    def test_weights_and_lightening_darkening(self):
        weights = module.LumColorCorrect.vignette_weights(9, 9, 0.2, 0.5)
        pixels = np.full((9, 9, 3), 128, dtype=np.uint8)
        dark = module.LumColorCorrect.apply_vignette(pixels, weights, -0.5)
        light = module.LumColorCorrect.apply_vignette(pixels, weights, 0.5)
        self.assertEqual(dark[4, 4, 0], 128)
        self.assertEqual(light[4, 4, 0], 128)
        self.assertEqual(dark[0, 0, 0], 64)
        self.assertEqual(light[0, 0, 0], 191)
        hard = module.LumColorCorrect.vignette_weights(9, 9, 0.5, 0)
        self.assertEqual(set(np.unique(hard)), {0, 1})
        self.assertGreater(module.LumColorCorrect.vignette_weights(9, 9, 0.1, 0.5)[2, 2, 0],
                           module.LumColorCorrect.vignette_weights(9, 9, 0.5, 0.5)[2, 2, 0])

    def test_node_batch_mask_and_default(self):
        node = module.LumColorCorrect()
        defaults = {name: config[1].get("default", config[0][0] if isinstance(config[0], list) else None)
                    for name, config in node.INPUT_TYPES()["required"].items() if name != "image"}
        image = torch.full((2, 9, 9, 3), 0.5)
        mask = torch.stack([torch.ones((9, 9)), torch.zeros((9, 9))])
        off = node.lum_color_correct(image, mask=mask, **defaults)[0]
        defaults["vignette_amount"] = -0.5
        dark = node.lum_color_correct(image, mask=mask, **defaults)[0]
        self.assertTrue(torch.equal(off[1], dark[1]))
        self.assertLess(dark[0, 0, 0, 0], off[0, 0, 0, 0])
        self.assertEqual(dark[0, 4, 4, 0], off[0, 4, 4, 0])

    def test_contrast_respects_batch_and_soft_masks(self):
        node = module.LumColorCorrect()
        defaults = {name: config[1].get("default", config[0][0] if isinstance(config[0], list) else None)
                    for name, config in node.INPUT_TYPES()["required"].items() if name != "image"}
        pixels = torch.tensor([0.2, 0.8, 0.2, 0.8]).reshape(1, 1, 4, 1).repeat(2, 1, 1, 3)
        mask = torch.tensor([[[1., 0.5, 0., 1.]], [[0., 0., 0., 0.]]])
        original = node.lum_color_correct(pixels, mask=mask, **defaults)[0]
        defaults["contrast"] = 0
        corrected = node.lum_color_correct(pixels, mask=mask, **defaults)[0]
        self.assertTrue(torch.equal(original[1], corrected[1]))
        self.assertTrue(torch.equal(original[0, 0, 2], corrected[0, 0, 2]))
        self.assertGreater(corrected[0, 0, 0, 0], original[0, 0, 0, 0])
        self.assertLess(corrected[0, 0, 1, 0], original[0, 0, 1, 0])
        self.assertGreater(corrected[0, 0, 1, 0], corrected[0, 0, 3, 0])

    def test_brightness_after_contrast_respects_mask(self):
        node = module.LumColorCorrect()
        defaults = {name: config[1].get("default", config[0][0] if isinstance(config[0], list) else None)
                    for name, config in node.INPUT_TYPES()["required"].items() if name != "image"}
        image = torch.tensor([0.2, 0.8, 0.2, 0.8]).reshape(1, 1, 4, 1).repeat(1, 1, 1, 3)
        mask = torch.tensor([[[1., 0.5, 0., 1.]]])
        original = node.lum_color_correct(image, mask=mask, **defaults)[0]
        defaults.update(contrast=0, brightness=0.5)
        adjusted = node.lum_color_correct(image, mask=mask, **defaults)[0]
        self.assertTrue(torch.equal(original[0, 0, 2], adjusted[0, 0, 2]))
        self.assertAlmostEqual(adjusted[0, 0, 0, 0].item(), 64 / 255, delta=1 / 255)
        self.assertGreater(adjusted[0, 0, 1, 0], adjusted[0, 0, 3, 0])


if __name__ == "__main__":
    unittest.main()
