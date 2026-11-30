# Unit tests for Basic_ViT / ViT representation and agent config plumbing.

import contextlib
import os
import tempfile
import unittest
from argparse import Namespace
from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch

from xuance.common import get_arguments
from xuance.torch import REGISTRY_Representation
from xuance.torch.agents import DDQN_Agent, MAPPO_Agents, PPO_Agent
from xuance.torch.rl_models.modules import RepresentationOutput
from xuance.torch.rl_models.representations.vit import Basic_ViT, ViT


@contextlib.contextmanager
def _temp_workdir():
    """Run an agent test in a temporary directory so log/model folders do not pollute the repo."""
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        try:
            yield tmpdir
        finally:
            os.chdir(orig_cwd)


class _DummyArrayLike:
    """Minimal LazyFrames-like wrapper implementing ``__array__``."""

    def __init__(self, array: np.ndarray):
        self._array = array

    def __array__(self, dtype=None):
        return self._array.astype(dtype) if dtype is not None else self._array


class TestViTRepresentation(unittest.TestCase):
    """Verify Basic_ViT shapes, channel/frame semantics, SDPA path, and agent integration."""

    def test_registry_and_output_contract(self):
        self.assertIn("Basic_ViT", REGISTRY_Representation)
        rep = REGISTRY_Representation["Basic_ViT"](
            input_shape=(84, 84, 4),
            image_patch_size=12,
            frame_patch_size=1,
            final_dim=64,
            embedding_dim=64,
            depth=1,
            heads=2,
            FFN_dim=64,
            device="cpu",
        )
        self.assertEqual(rep.output_shapes, {"state": (64,)})
        self.assertIsNone(rep.model.cls_token)

        obs = np.random.randint(0, 256, size=(4, 84, 84, 4), dtype=np.uint8)
        out = rep(obs, extra_kwarg="ignored")
        self.assertIsInstance(out, RepresentationOutput)
        self.assertEqual(out.embeddings.shape, (4, 64))
        self.assertTrue(torch.isfinite(out.embeddings).all())

        out.embeddings.sum().backward()
        for param in rep.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_rgb_and_non_square_shapes(self):
        # Non-square RGB stack: height=48, width=64, 4 frames * 3 RGB channels = 12.
        rep = Basic_ViT(
            input_shape=(48, 64, 12),
            image_patch_size=(12, 16),
            frame_patch_size=2,
            final_dim=32,
            embedding_dim=48,
            depth=2,
            heads=4,
            FFN_dim=96,
            channels=3,
            pool="cls",
            device="cpu",
        )
        self.assertEqual(rep.channels, 3)
        self.assertEqual(rep.frames, 4)
        self.assertIsNotNone(rep.model.cls_token)

        obs = torch.randint(0, 256, size=(3, 48, 64, 12), dtype=torch.uint8)
        out = rep(obs)
        self.assertEqual(out.embeddings.shape, (3, 32))
        out.embeddings.sum().backward()
        for param in rep.parameters():
            self.assertIsNotNone(param.grad)

    def test_obs_type_rgb_inference_and_2d_input(self):
        rep_rgb = Basic_ViT(
            input_shape=(24, 32, 6),
            obs_type="rgb",
            image_patch_size=8,
            frame_patch_size=2,
            device="cpu",
        )
        self.assertEqual(rep_rgb.channels, 3)
        self.assertEqual(rep_rgb.frames, 2)
        self.assertEqual(rep_rgb(np.zeros((2, 24, 32, 6), dtype=np.uint8)).embeddings.shape, (2, 64))

        rep_2d = Basic_ViT(input_shape=(32, 48), device="cpu")
        self.assertEqual(rep_2d.channels, 1)
        self.assertEqual(rep_2d.frames, 1)
        self.assertEqual(rep_2d(torch.zeros((2, 32, 48))).embeddings.shape, (2, 64))
        self.assertEqual(rep_2d(torch.zeros((32, 48))).embeddings.shape, (64,))

    def test_unbatched_lazyframes_and_marl_leading_dims(self):
        rep = Basic_ViT(input_shape=(24, 24, 4), image_patch_size=12, final_dim=16, device="cpu")

        single_obs = _DummyArrayLike(np.ones((24, 24, 4), dtype=np.uint8))
        out_single = rep(single_obs)
        self.assertEqual(out_single.embeddings.shape, (16,))

        marl_obs = torch.rand((2, 3, 24, 24, 4)) * 255.0
        out_marl = rep(marl_obs)
        self.assertEqual(out_marl.embeddings.shape, (2, 3, 16))

        # Verify deepcopy and eval mode work cleanly.
        rep_copy = deepcopy(rep)
        rep_copy.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(rep(marl_obs).embeddings, rep_copy(marl_obs).embeddings))

    def test_vit_4d_and_5d_equivalence(self):
        backbone = ViT(
            input_shape=(24, 32, 6),
            image_patch_size=8,
            frame_patch_size=1,
            final_dim=16,
            embedding_dim=32,
            depth=1,
            heads=2,
            FFN_dim=64,
            channels=3,
            dim_head=16,
        )
        backbone.eval()
        video_5d = torch.randn(2, 3, 2, 24, 32)
        # Channel-last Atari stack ordering after permute(0, 3, 1, 2) has (F, C) in dim 1.
        video_4d = video_5d.transpose(1, 2).reshape(2, 6, 24, 32)
        with torch.no_grad():
            self.assertTrue(torch.allclose(backbone(video_5d), backbone(video_4d), atol=1e-6))

    def test_invalid_arguments_raise_value_error(self):
        with self.assertRaises(ValueError):
            Basic_ViT(input_shape=(84,), device="cpu")
        with self.assertRaises(ValueError):
            Basic_ViT(input_shape=(84, 84, 4), image_patch_size=10, device="cpu")
        with self.assertRaises(ValueError):
            Basic_ViT(input_shape=(84, 84, 4), frame_patch_size=3, device="cpu")
        with self.assertRaises(ValueError):
            Basic_ViT(input_shape=(84, 84, 4), channels=3, device="cpu")
        with self.assertRaises(ValueError):
            Basic_ViT(input_shape=(84, 84, 4), pool="invalid", device="cpu")

    def test_agent_integration_ddqn_ppo_and_mappo(self):
        obs_space = gym.spaces.Box(low=0, high=255, shape=(24, 24, 4), dtype=np.uint8)
        act_space = gym.spaces.Discrete(4)

        with _temp_workdir():
            ddqn_cfg = get_arguments(
                algo="ddqn",
                env="atari",
                env_id="ALE/Breakout-v5",
                parser_args=Namespace(
                    dl_toolbox="torch",
                    device="cpu",
                    render=False,
                    representation="Basic_ViT",
                    image_patch_size=12,
                    frame_patch_size=1,
                    final_dim=32,
                    embedding_dim=32,
                    depth=1,
                    heads=2,
                    FFN_dim=32,
                    q_hidden_size=[32],
                    parallels=1,
                    buffer_size=16,
                    batch_size=4,
                    running_steps=100,
                    start_training=4,
                    logger="tensorboard",
                ),
            )
            ddqn_agent = DDQN_Agent(config=ddqn_cfg, observation_space=obs_space, action_space=act_space)
            batch_obs = np.random.randint(0, 256, size=(4, 24, 24, 4), dtype=np.uint8)
            model_out = ddqn_agent.model(batch_obs)
            self.assertEqual(model_out.values.shape, (4, 4))
            model_out.values.sum().backward()
            ddqn_agent.finish()

            # Minimal PPO config relying on Basic_ViT defaults when optional ViT keys are absent.
            ppo_cfg = get_arguments(
                algo="ppo",
                env="atari",
                env_id="ALE/Breakout-v5",
                parser_args=Namespace(
                    dl_toolbox="torch",
                    device="cpu",
                    render=False,
                    representation="Basic_ViT",
                    actor_hidden_size=[32],
                    critic_hidden_size=[32],
                    parallels=1,
                    horizon_size=4,
                    n_epochs=1,
                    n_minibatch=1,
                    running_steps=16,
                    logger="tensorboard",
                ),
            )
            ppo_agent = PPO_Agent(config=ppo_cfg, observation_space=obs_space, action_space=act_space)
            ppo_out = ppo_agent.model(batch_obs)
            self.assertEqual(ppo_out.values.shape, (4,))
            self.assertEqual(ppo_out.distributions.logits.shape, (4, 4))
            ppo_agent.finish()

            # Verify MARL agent representation plumbing builds Basic_ViT cleanly.
            agent_keys = ["agent_0", "agent_1"]
            mappo_cfg = get_arguments(
                algo="mappo",
                env="atari",
                env_id="basketball_pong_v3",
                parser_args=Namespace(
                    dl_toolbox="torch",
                    device="cpu",
                    render=False,
                    representation="Basic_ViT",
                    image_patch_size=12,
                    frame_patch_size=1,
                    final_dim=32,
                    embedding_dim=32,
                    depth=1,
                    heads=2,
                    FFN_dim=32,
                    actor_hidden_size=[32],
                    critic_hidden_size=[32],
                    parallels=1,
                    buffer_size=4,
                    n_epochs=1,
                    n_minibatch=1,
                    running_steps=16,
                    use_global_state=False,
                    logger="tensorboard",
                ),
            )
            ma_obs_space = {k: obs_space for k in agent_keys}
            ma_act_space = {k: act_space for k in agent_keys}
            mappo_agent = MAPPO_Agents(
                config=mappo_cfg,
                num_agents=2,
                agent_keys=agent_keys,
                state_space=obs_space,
                observation_space=ma_obs_space,
                action_space=ma_act_space,
            )
            obs_list = [{k: np.zeros((24, 24, 4), dtype=np.uint8) for k in agent_keys} for _ in range(2)]
            obs_input, agent_indices, avail_actions = mappo_agent._build_inputs(obs_list)
            ma_out = mappo_agent.model(obs_input, agent_indices=agent_indices, avail_actions=avail_actions)
            self.assertEqual(ma_out.actions.grouped_tensor[mappo_agent.group_keys[0]].shape, (2, 2, 1))
            val_out = mappo_agent.model.get_values(observations=obs_input, agent_indices=agent_indices)
            self.assertEqual(val_out.values.grouped_tensor[mappo_agent.group_keys[0]].shape, (2, 2, 1))
            mappo_agent.finish()

            with self.assertRaises(AttributeError):
                ddqn_agent._build_representation("NonExistent_Rep", obs_space, ddqn_cfg)


if __name__ == "__main__":
    unittest.main()
