import numpy as np
import torch
from xuance.common import RecurrentOffPolicyBuffer
from xuance.torch import Module, Tensor
from xuance.torch.agents.qlearning_family.dqn_agent import DQN_Agent
from xuance.torch.rl_models.modules import ActionOutput
from xuance.torch.rl_models.architectures import DeepRecurrentQNetwork


class DRQN_Agent(DQN_Agent):
    """Deep recurrent Q-network with episode-based sequence replay."""

    def _build_memory(self, auxiliary_info_shape=None) -> RecurrentOffPolicyBuffer:
        self.atari = True if self.config.env_name == "Atari" else False
        Buffer = RecurrentOffPolicyBuffer(
            observation_space=self.observation_space,
            action_space=self.action_space,
            auxiliary_shape=auxiliary_info_shape,
            n_envs=self.n_envs,
            buffer_size=self.config.buffer_size,
            batch_size=self.config.batch_size,
            episode_length=self.episode_length,
            lookup_length=self.config.lookup_length
        )
        return Buffer

    def _build_model(self) -> Module:
        # build representation.
        representation = self._build_representation(self.config.representation, self.observation_space, self.config)

        # build RL model.
        model = DeepRecurrentQNetwork(
            representation=representation,
            recurrent_hidden_size=self.config.recurrent_hidden_size,
            recurrent_layer_N=self.config.recurrent_layer_N,
            dropout=self.config.dropout,
            action_space=self.action_space,
            rnn=self.config.rnn,
            initializer=self.initializer,
            device=self.device,
            use_distributed_training=self.distributed_training
        )

        return model

    @torch.no_grad()
    def get_actions(
            self,
            observations: np.ndarray | Tensor,
            test_mode: bool = False,
            rnn_states=None
    ) -> ActionOutput:
        if rnn_states is None:
            rnn_states = self.model.init_rnn_states(observations.shape[0])

        rnn_states_new, model_output = self.model(observations[:, None], rnn_states)
        actions = model_output.actions
        if not test_mode:
            actions = self.exploration(actions)

        return ActionOutput(
            actions=actions,
            rnn_states=rnn_states_new
        )
