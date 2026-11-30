# Test module exports and output dataclass type annotations for PyTorch RL models.

import types
import typing
import unittest

import torch
from xuance.torch.rl_models.modules import (
    ActionOutput,
    CategoricalDistribution,
    Distribution,
    IdentityEncoder,
    IdentityFeatureFusion,
    MARLActionOutput,
    ModelOutput,
    MultiAgentModelOutput,
    RepresentationOutput,
    StochasticActorOutput,
    build_identity_encoder,
)
from xuance.torch.rl_models.representations import AgentFeatureEncoder, Basic_MLP


class TestRLModelsModules(unittest.TestCase):
    """Verify module exports and runtime-valid type hints on output dataclasses."""

    def test_distribution_export(self):
        self.assertTrue(issubclass(CategoricalDistribution, Distribution))

    def test_output_distribution_type_hints(self):
        for cls in (
            StochasticActorOutput,
            ModelOutput,
            MultiAgentModelOutput,
            ActionOutput,
        ):
            hints = typing.get_type_hints(cls)
            dist_hint = hints["distributions"]
            self.assertNotIsInstance(dist_hint, types.ModuleType)
            for arg in typing.get_args(dist_hint):
                self.assertNotIsInstance(arg, types.ModuleType)

    def test_output_dataclasses_instantiation(self):
        model_out = ModelOutput()
        self.assertIsNone(model_out.distributions)

        ma_out = MultiAgentModelOutput()
        self.assertIsNone(ma_out.distributions)

        action_out = ActionOutput(env_actions=[0])
        self.assertIsNone(action_out.distributions)

        marl_out = MARLActionOutput(env_actions=[])
        self.assertEqual(marl_out.env_actions, [])

        rep_out = RepresentationOutput(embeddings=torch.zeros(1, 1))
        actor_out = StochasticActorOutput(representations=rep_out)
        self.assertIsNone(actor_out.distributions)

    def test_identity_feature_fusion_modes(self):
        obs_feat = torch.ones(2, 8)
        id_feat = torch.full((2, 4), 0.5)

        concat_fusion = IdentityFeatureFusion(8, 4, mode="concat")
        self.assertEqual(concat_fusion.output_dim, 12)
        self.assertEqual(concat_fusion(obs_feat, id_feat).shape, (2, 12))

        add_fusion = IdentityFeatureFusion(8, 4, mode="add", device="cpu")
        self.assertEqual(add_fusion.output_dim, 8)
        self.assertEqual(add_fusion(obs_feat, id_feat).shape, (2, 8))

        film_fusion = IdentityFeatureFusion(8, 4, mode="film", device="cpu")
        self.assertEqual(film_fusion.output_dim, 8)
        film_out = film_fusion(obs_feat, id_feat)
        self.assertEqual(film_out.shape, (2, 8))
        film_out.sum().backward()
        self.assertIsNotNone(film_fusion.modulation.weight.grad)

        # Verify numerical identity when modulation weights and biases are zero: (1 + 0) * x + 0 == x.
        with torch.no_grad():
            film_fusion.modulation.weight.zero_()
            film_fusion.modulation.bias.zero_()
            self.assertTrue(torch.allclose(film_fusion(obs_feat, id_feat), obs_feat))

        self.assertTrue(torch.allclose(film_fusion(obs_feat, None), obs_feat))

        none_encoder = build_identity_encoder(num_identities=1, mode="embedding", embedding_dim=4)
        self.assertEqual(none_encoder.output_dim, 0)
        self.assertIsNone(none_encoder(torch.zeros(2, 1, dtype=torch.long)))

        emb_encoder = IdentityEncoder(num_identities=3, mode="embedding", embedding_dim=4)
        encoded = emb_encoder(torch.tensor([[0], [2]], dtype=torch.long))
        self.assertEqual(encoded.shape, (2, 4))

        obs_rep = Basic_MLP(input_shape=(6,), hidden_sizes=[8], device="cpu")
        agent_encoder = AgentFeatureEncoder(
            representation=obs_rep,
            identity_encoder=emb_encoder,
            fusion=film_fusion,
        )
        fused_out = agent_encoder(
            observations=torch.ones(2, 6),
            agent_indices=torch.tensor([[0], [2]], dtype=torch.long),
        )
        self.assertEqual(fused_out.embeddings.shape, (2, 8))
        self.assertEqual(fused_out.aux["identity"].shape, (2, 4))

        with self.assertRaises(ValueError):
            IdentityFeatureFusion(8, 4, mode="invalid")


if __name__ == "__main__":
    unittest.main()
