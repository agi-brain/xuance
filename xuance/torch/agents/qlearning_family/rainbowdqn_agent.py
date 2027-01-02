from argparse import Namespace
from gymnasium.spaces import Space
import numpy as np
import torch

from xuance.common import Optional, PerNStepOffPolicyBuffer, PerNStepOffPolicyBuffer_Atari, BaseCallback
from xuance.environment import DummyVecEnv, SubprocVecEnv
from xuance.torch import Module, Tensor
from xuance.torch.agents.qlearning_family.dqn_agent import DQN_Agent
from xuance.torch.rl_models.architectures import RainbowDeepQNetwork
from xuance.torch.rl_models.modules import ActionOutput


class RainbowDQN_Agent(DQN_Agent):
    """Rainbow Deep Q-Network agent."""

    def __init__(
            self,
            config: Namespace,
            envs: Optional[DummyVecEnv | SubprocVecEnv] = None,
            observation_space: Optional[Space] = None,
            action_space: Optional[Space] = None,
            callback: Optional[BaseCallback] = None
    ):
        self.atom_num = getattr(config, "atom_num", 51)
        self.v_min = getattr(config, "v_min", -10.0)
        self.v_max = getattr(config, "v_max", 10.0)

        self.noisy_std = getattr(config, "noisy_std", 0.5)
        self.n_step = getattr(config, "n_step", 3)

        self.PER_alpha = getattr(config, "PER_alpha", 0.5)
        self.PER_beta0 = getattr(config, "PER_beta0", 0.4)
        self.PER_beta = self.PER_beta0
        self.PER_eps = getattr(config, "PER_eps", 1e-6)

        super().__init__(config, envs, observation_space, action_space, callback)

    def _get_agent_state(self) -> dict:
        state = super()._get_agent_state()
        state["PER_beta"] = float(self.PER_beta)
        return state

    def _load_agent_state(self, state: dict) -> None:
        super()._load_agent_state(state)

        if state.get("PER_beta") is not None:
            self.PER_beta = float(state["PER_beta"])

    def _build_model(self) -> Module:
        representation = self._build_representation(self.config.representation, self.observation_space, self.config)

        model = RainbowDeepQNetwork(
            representation=representation,
            hidden_size=self.config.q_hidden_size,
            action_space=self.action_space,
            atom_num=self.atom_num,
            v_min=self.v_min,
            v_max=self.v_max,
            noisy_std=self.noisy_std,
            normalizer=self.normalize_fn,
            activation=self.activation,
            device=self.device,
            use_distributed_training=self.distributed_training
        )
        return model

    def _build_memory(self, auxiliary_info_shape=None):
        self.atari = self.config.env_name == "Atari"

        Buffer = PerNStepOffPolicyBuffer_Atari if self.atari else PerNStepOffPolicyBuffer

        return Buffer(
            observation_space=self.observation_space,
            action_space=self.action_space,
            auxiliary_shape=auxiliary_info_shape,
            n_envs=self.n_envs,
            buffer_size=self.buffer_size,
            batch_size=self.batch_size,
            alpha=self.PER_alpha,
            n_step=self.n_step,
            gamma=self.gamma,
            priority_eps=self.PER_eps
        )

    @torch.no_grad()
    def get_actions(
            self,
            observations: np.ndarray | Tensor,
            test_mode: bool = False
    ) -> ActionOutput:

        if not test_mode:

            if not self.model.training:
                self.model.train()

            # Reset only the online network noise.
            head = self.model.eval_Z_head
            getattr(head, "module", head).reset_noise()

            return ActionOutput(actions=self.model(observations).actions)

        modes = [(module, module.training) for module in self.model.modules()]

        try:
            self.model.eval()
            return ActionOutput(actions=self.model(observations).actions)
        finally:
            for module, training in modes:
                module.training = training

    def train_epochs(self, n_epochs=1) -> dict:
        train_info = {}
        progress = min(self.current_step / max(1, self.config.running_steps), 1.0)
        self.PER_beta = self.PER_beta0 + (1.0 - self.PER_beta0) * progress

        for _ in range(n_epochs):
            samples = self.memory.sample(beta=self.PER_beta)
            priorities, update_info = self.learner.update(**samples)
            self.memory.update_priorities(samples["indices"], priorities)
            train_info.update(update_info)

        train_info["PER_beta"] = self.PER_beta

        return train_info
