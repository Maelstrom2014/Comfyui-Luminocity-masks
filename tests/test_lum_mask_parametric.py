import importlib.util
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
package = types.ModuleType("maelstrom_parametric_test")
package.__path__ = [str(root)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".lum_mask_parametric", root / "lum_mask_parametric.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ParametricMaskTest(unittest.TestCase):
    def test_curves_and_boundaries(self):
        curve = module.LumMaskParametric.make_curve("range", 64, 192, 32, 128, 64, 1, False)
        self.assertEqual((curve[32], curve[64], curve[192], curve[224]), (0, 1, 1, 0))
        self.assertAlmostEqual(curve[48], 0.5)
        hard = module.LumMaskParametric.make_curve("range", 64, 192, 0, 128, 64, .5, True)
        self.assertEqual((hard[63], hard[64], hard[192], hard[193]), (.5, 0, 0, .5))
        bell = module.LumMaskParametric.make_curve("bell", 0, 255, 0, 128, 32, 1, False)
        self.assertAlmostEqual(bell[128], 1)
        self.assertAlmostEqual(bell[96], np.exp(-.5), places=6)
        with self.assertRaisesRegex(ValueError, "range_min"):
            module.LumMaskParametric.make_curve("range", 200, 100, 0, 128, 32, 1, False)

    def test_batch_mask_and_channel_preview(self):
        node = module.LumMaskParametric()
        image = torch.tensor([[[[0., 0., 0.], [128/255, 128/255, 128/255], [1., 1., 1.]]]]).repeat(2, 1, 1, 1)
        result, mask, preview = node.create_mask(image, mode="range", range_min=64, range_max=192,
                                                  edge_softness=0, make_info_image="no")
        self.assertTrue(torch.equal(result, image))
        self.assertEqual(tuple(mask.shape), (2, 1, 3))
        self.assertEqual(mask[0, 0].tolist(), [0, 1, 0])
        self.assertEqual(tuple(preview.shape), (2, 1, 3, 3))
        _, _, graph = node.create_mask(image[:1], lum_channel="R", make_info_image="yes")
        self.assertEqual(graph.shape[0], 1)


if __name__ == "__main__": unittest.main()
