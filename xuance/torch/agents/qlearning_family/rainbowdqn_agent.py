from copy import deepcopy
from argparse import Namespace
from gymnasium.spaces import Space
import numpy as np
from tqdm import tqdm
import torch

from xuance.common import (
    Optional,
    PerNStepOffPolicyBuffer,
    PerNStepOffPolicyBuffer_Atari,
    BaseCallback,
)
from xuance.environment import DummyVecEnv, SubprocVecEnv
from xuance.torch import Module, Tensor
from xuance.torch.agents import OffPolicyAgent
from xuance.torch.rl_models.architectures import RainbowDeepQNetwork
from xuance.torch.rl_models.modules import ActionOutput


class RainbowDQN_Agent(OffPolicyAgent):
    """The implementation of Rainbow DQN agent.

    Args:
        config: the Namespace variable that provides hyperparameters and other settings.
        envs: the vectorized environments.
        observation_space: optional observation space when ``envs`` is None.
        action_space: optional action space when ``envs`` is None.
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
        self.atom_num = getattr(config, "atom_num", 51)
        self.v_min = getattr(config, "v_min", -10.0)
        self.v_max = getattr(config, "v_max", 10.0)
        self.noisy_std = getattr(config, "noisy_std", 0.5)
        self.n_step = getattr(config, "n_step", 3)
        self.PER_alpha = getattr(config, "PER_alpha", 0.5)
        self.PER_beta0 = getattr(config, "PER_beta0", 0.4)
        self.PER_beta = self.PER_beta0
        self.PER_eps = getattr(config, "PER_eps", 1e-6)

        super(RainbowDQN_Agent, self).__init__(config, envs, observation_space, action_space, callback)

        self.model = self._build_model()
        self.memory = self._build_memory()
        self.learner = self._build_learner(self.config, self.model, self.callback)

    def _get_agent_state(self) -> dict:
        state = super()._get_agent_state()
        state["PER_beta"] = float(self.PER_beta)
        return state

    def _load_agent_state(self, state: dict) -> None:
        super()._load_agent_state(state)
        if "PER_beta" in state and state["PER_beta"] is not None:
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
            use_distributed_training=self.distributed_training,
        )
        return model

    def _build_memory(self, auxiliary_info_shape=None):
        self.atari = self.config.env_name == "Atari"
        buffer_cls = PerNStepOffPolicyBuffer_Atari if self.atari else PerNStepOffPolicyBuffer
        return buffer_cls(
            observation_space=self.observation_space,
            action_space=self.action_space,
            auxiliary_shape=auxiliary_info_shape,
            n_envs=self.n_envs,
            buffer_size=self.buffer_size,
            batch_size=self.batch_size,
            alpha=self.PER_alpha,
            n_step=self.n_step,
            gamma=self.gamma,
            priority_eps=self.PER_eps,
        )

    @torch.no_grad()
    def get_actions(
            self,
            observations: np.ndarray | Tensor,
            test_mode: bool = False
    ) -> ActionOutput:
        if test_mode:
            was_training = self.model.training
            self.model.eval()
            actions = self.model(observations).actions
            if was_training:
                self.model.train()
        else:
            self.model.train()
            self.model.reset_noise()
            actions = self.model(observations).actions

        if not self.is_tensor_memory:
            actions = actions.cpu().numpy()

        return ActionOutput(env_actions=actions)

    def train_epochs(self, n_epochs=1) -> dict:
        train_info = {}
        running_steps = max(1, getattr(self.config, "running_steps", 1))
        self.PER_beta = min(1.0, self.PER_beta0 + (1.0 - self.PER_beta0) * (self.current_step / running_steps))
        for _ in range(n_epochs):
            samples = self.memory.sample(self.PER_beta)
            priorities, step_info = self.learner.update(**samples)
            self.memory.update_priorities(samples['indices'], priorities)
            train_info.update(step_info)
        train_info["PER_beta"] = self.PER_beta
        return train_info

    def train(self, train_steps: int) -> dict:
        train_info = {}
        obs = self.train_envs.buf_obs
        for _ in tqdm(range(train_steps)):
            self.obs_rms.update(obs)
            obs = self._process_observation(obs)
            policy_out = self.get_actions(obs, test_mode=False)
            actions = policy_out.env_actions
            next_obs, rewards, terminals, truncations, infos = self.train_envs.step(actions)

            self.callback.on_train_step(
                self.current_step,
                envs=self.train_envs,
                model=self.model,
                obs=obs,
                policy_out=policy_out,
                next_obs=next_obs,
                rewards=rewards,
                terminals=terminals,
                truncations=truncations,
                infos=infos,
                train_steps=train_steps,
            )

            self.memory.store(
                obs,
                actions,
                self._process_reward(rewards),
                terminals,
                self._process_observation(next_obs),
                truncations=truncations,
            )
            if self._can_update_policy():
                update_info = self.train_epochs(n_epochs=self.n_epochs)
                self.log_infos(update_info, self.current_step)
                train_info.update(update_info)
                self.callback.on_train_epochs_end(
                    self.current_step,
                    model=self.model,
                    memory=self.memory,
                    current_episode=self.current_episode,
                    train_steps=train_steps,
                    update_info=update_info,
                    per_beta=self.PER_beta,
                )

            self.returns = self.gamma * self.returns + rewards
            obs = deepcopy(next_obs)
            for i in range(self.n_envs):
                if terminals[i] or truncations[i]:
                    if self.atari and (not truncations[i]):
                        pass
                    else:
                        obs[i] = infos[i]["reset_obs"]
                        self.train_envs.buf_obs[i] = obs[i]
                        self.ret_rms.update(self.returns[i:i + 1])
                        self.returns[i] = 0.0
                        self.current_episode[i] += 1
                        if self.use_wandb:
                            episode_info = {
                                f"Episode-Steps/rank_{self.rank}/env-{i}": infos[i]["episode_step"],
                                f"Train-Episode-Rewards/rank_{self.rank}/env-{i}": infos[i]["episode_score"],
                            }
                        else:
                            episode_info = {
                                f"Episode-Steps/rank_{self.rank}": {f"env-{i}": infos[i]["episode_step"]},
                                f"Train-Episode-Rewards/rank_{self.rank}": {f"env-{i}": infos[i]["episode_score"]},
                            }
                        self.log_infos(episode_info, self.current_step)
                        train_info.update(episode_info)
                        self.callback.on_train_episode_info(
                            envs=self.train_envs,
                            model=self.model,
                            env_id=i,
                            infos=infos,
                            rank=self.rank,
                            use_wandb=self.use_wandb,
                            current_step=self.current_step,
                            current_episode=self.current_episode,
                            train_steps=train_steps,
                        )

            self.current_step += self.n_envs
            self.callback.on_train_step_end(
                self.current_step,
                envs=self.train_envs,
                model=self.model,
                train_steps=train_steps,
                train_info=train_info,
            )
        return train_info
