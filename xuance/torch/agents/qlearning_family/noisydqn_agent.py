import torch

from xuance.torch import Module
from xuance.torch.agents.qlearning_family.dqn_agent import DQN_Agent
from xuance.torch.rl_models.architectures import NoisyDeepQNetwork
from xuance.torch.rl_models.modules import ActionOutput


class NoisyDQN_Agent(DQN_Agent):
    """DQN with learned, factorised parameter noise in the Q head."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Disable action-space exploration.
        self.e_greedy = self.noise_scale = None

    def _build_model(self) -> Module:
        # Build representation.
        representation = self._build_representation(
            self.config.representation,
            self.observation_space,
            self.config
        )

        return NoisyDeepQNetwork(
            representation=representation,
            hidden_size=self.config.q_hidden_size,
            action_space=self.action_space,
            noisy_std=getattr(self.config, "noisy_std", 0.5),
            normalizer=self.normalize_fn,
            activation=self.activation,
            device=self.device,
            use_distributed_training=self.distributed_training
        )

    @torch.no_grad()
    def get_actions(
            self,
            observations,
            test_mode: bool = False
    ) -> ActionOutput:

        if not test_mode:
            return ActionOutput(actions=self.model(observations).actions)

        modes = [(module, module.training) for module in self.model.modules()]

        try:
            self.model.eval()

            return ActionOutput(
                actions=self.model(observations).actions
            )

        finally:
            for module, training in modes:
                module.training = training
