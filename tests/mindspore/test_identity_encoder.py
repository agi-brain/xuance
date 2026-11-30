# Unit tests for MindSpore IdentityFeatureFusion modes.

import unittest

import numpy as np
from mindspore import Tensor

from xuance.mindspore.rl_models.modules import IdentityFeatureFusion


class TestMindSporeIdentityFusion(unittest.TestCase):
    """Verify IdentityFeatureFusion modes (concat, add, film) in MindSpore."""

    def test_identity_feature_fusion_modes(self):
        obs_feat = Tensor(np.ones((2, 8), dtype=np.float32))
        id_feat = Tensor(np.full((2, 4), 0.5, dtype=np.float32))

        concat_fusion = IdentityFeatureFusion(8, 4, mode="concat")
        self.assertEqual(concat_fusion.output_dim, 12)
        self.assertEqual(concat_fusion(obs_feat, id_feat).shape, (2, 12))

        add_fusion = IdentityFeatureFusion(8, 4, mode="add")
        self.assertEqual(add_fusion.output_dim, 8)
        self.assertEqual(add_fusion(obs_feat, id_feat).shape, (2, 8))

        film_fusion = IdentityFeatureFusion(8, 4, mode="film")
        self.assertEqual(film_fusion.output_dim, 8)
        self.assertEqual(film_fusion(obs_feat, id_feat).shape, (2, 8))
        self.assertEqual(film_fusion(obs_feat, None).shape, (2, 8))

        with self.assertRaises(ValueError):
            IdentityFeatureFusion(8, 4, mode="invalid")


if __name__ == "__main__":
    unittest.main()
