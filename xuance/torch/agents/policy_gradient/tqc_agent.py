import gymnasium
import numpy as np
from copy import deepcopy
from argparse import Namespace

import torch
from gymnasium.spaces import Space
from xuance.common import Optional, BaseCallback
from xuance.environment import DummyVecEnv, SubprocVecEnv
from xuance.torch import Module, Tensor
from xuance.torch.utils import ActivationFunctions
from xuance.torch.agents import OffPolicyAgent
from xuance.torch.rl_models import (
    SAC_GaussianActor,
    QuantileEnsembleActionValueCritic,
    TruncatedQuantileActorCritic,
)
from xuance.torch.rl_models.modules import ActionOutput


class TQC_Agent(OffPolicyAgent):
    """The implementation of Truncated Quantile Critics (TQC) agent.

    Args:
        config: the Namespace variable that provides hyperparameters and other settings.
        envs: the vectorized environments.
        observation_space: optional observation space when `envs` is None.
        action_space: optional action space when `envs` is None.
        callback: A user-defined callback function object to inject custom logic during training.
    """

    def __init__(
            self,
            config: Namespace,
            envs: Optional[DummyVecEnv | SubprocVecEnv] = None,
            observation_space: Optional[Space] = None,
            action_space: Optional[Space] = None,
            callback: Optional[BaseCallback] = None
    ):
        super(TQC_Agent, self).__init__(config, envs, observation_space, action_space, callback)
        self.model = self._build_model()
        self.memory = self._build_memory()
        self.learner = self._build_learner(self.config, self.model, self.callback)

    def _build_model(self) -> Module:
        if not isinstance(self.action_space, gymnasium.spaces.Box):
            raise NotImplementedError(f"TQC only supports Box action spaces, got {type(self.action_space)}.")

        representation = self._build_representation(self.config.representation, self.observation_space, self.config)
        actor = SAC_GaussianActor(
            representation=representation,
            actor_hidden_size=self.config.actor_hidden_size,
            action_space=self.action_space,
            normalizer=self.normalize_fn,
            initializer=self.initializer,
            activation=self.activation,
            activation_action=ActivationFunctions[self.config.activation_action],
            device=self.device,
        )
        critic = QuantileEnsembleActionValueCritic(
            representation=deepcopy(representation),
            action_space=self.action_space,
            critic_hidden_size=self.config.critic_hidden_size,
            n_critics=getattr(self.config, "n_critics", 5),
            n_quantiles=getattr(self.config, "n_quantiles", 25),
            normalizer=self.normalize_fn,
            initializer=self.initializer,
            activation=self.activation,
            device=self.device,
        )
        return TruncatedQuantileActorCritic(actor=actor, critic=critic)

    @torch.no_grad()
    def get_actions(
            self,
            observations: np.ndarray | Tensor,
            test_mode: Optional[bool] = False
    ) -> ActionOutput:
        """Select actions for training or deterministic evaluation.

        Parameters:
            observations (np.ndarray | Tensor): Input observations.
            test_mode (Optional[bool]): If True, return deterministic mean actions.

        Returns:
            ActionOutput containing environment actions.
        """
        actions_output = self.model(observations, deterministic=bool(test_mode)).actions
        actions = actions_output if self.is_tensor_memory else actions_output.cpu().numpy()
        return ActionOutput(env_actions=actions)
