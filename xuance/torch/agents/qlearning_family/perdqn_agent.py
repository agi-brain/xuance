from argparse import Namespace
from gymnasium.spaces import Space

from xuance.common import Optional, BaseCallback, PerNStepOffPolicyBuffer, PerNStepOffPolicyBuffer_Atari
from xuance.environment import DummyVecEnv, SubprocVecEnv
from xuance.torch.agents.qlearning_family.dqn_agent import DQN_Agent


class PerDQN_Agent(DQN_Agent):
    """DQN with Prioritized Experience Replay."""

    def __init__(
            self,
            config: Namespace,
            envs: Optional[DummyVecEnv | SubprocVecEnv] = None,
            observation_space: Optional[Space] = None,
            action_space: Optional[Space] = None,
            callback: Optional[BaseCallback] = None
    ):
        self.PER_beta0 = float(config.PER_beta0)
        self.PER_beta = self.PER_beta0

        super().__init__(config, envs, observation_space, action_space, callback)

    def _build_memory(self, auxiliary_info_shape=None):
        self.atari = self.config.env_name == "Atari"

        buffer_cls = (
            PerNStepOffPolicyBuffer_Atari
            if self.atari else PerNStepOffPolicyBuffer
        )

        return buffer_cls(
            observation_space=self.observation_space,
            action_space=self.action_space,
            auxiliary_shape=auxiliary_info_shape,
            n_envs=self.n_envs,
            buffer_size=self.buffer_size,
            batch_size=self.batch_size,
            alpha=self.config.PER_alpha,
            n_step=1,
            gamma=self.gamma,
            priority_eps=getattr(self.config, "PER_eps", 1e-6),
        )

    def _get_agent_state(self) -> dict:
        state = super()._get_agent_state()
        state["PER_beta"] = float(self.PER_beta)
        return state

    def _load_agent_state(self, state: dict) -> None:
        super()._load_agent_state(state)

        if state.get("PER_beta") is not None:
            self.PER_beta = float(state["PER_beta"])

    def train_epochs(self, n_epochs=1) -> dict:
        progress = min(self.current_step / max(1, self.config.running_steps), 1.0)
        self.PER_beta = self.PER_beta0 + (1.0 - self.PER_beta0) * progress

        train_info = {}
        for _ in range(n_epochs):
            samples = self.memory.sample(beta=self.PER_beta)
            priorities, step_info = self.learner.update(**samples)
            self.memory.update_priorities(samples["indices"], priorities)
            train_info.update(step_info)

        train_info["PER_beta"] = self.PER_beta
        train_info["epsilon-greedy"] = self.e_greedy

        return train_info
