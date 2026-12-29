import gymnasium
import numpy as np
import torch.distributed.optim.zero_redundancy_optimizer
from tqdm import tqdm
from copy import deepcopy
from argparse import Namespace
from gymnasium.spaces import Space
from xuance.common import Optional, BaseCallback
from xuance.environment import DummyVecEnv, SubprocVecEnv
from xuance.torch import Module
from xuance.torch.utils import ActivationFunctions
from xuance.torch.agents import OnPolicyAgent
from xuance.torch.rl_models.heads import GaussianActorHead, CategoricalActorHead, ValueHead
from xuance.torch.rl_models import CategoricalActor, GaussianActor
from xuance.torch.rl_models import StateValueCritic as Critic
from xuance.torch.rl_models import ActorCritic, SharedActorCritic
from xuance.torch.rl_models.modules import ActionOutput


class PPO_Agent(OnPolicyAgent):
    """The implementation of PPO agent.

    Args:
        config: the Namespace variable that provides hyperparameters and other settings.
        envs: the vectorized environments.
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
        super(PPO_Agent, self).__init__(config, envs, observation_space, action_space, callback)
        self.model = self._build_model()  # build RL model
        self.memory = self._build_memory(self.auxiliary_info_shape)  # build memory
        self.learner = self._build_learner(self.config, self.model, self.callback)  # build learner

    def _build_model(self) -> Module:
        shared_representation = getattr(self.config, "shared_representation", True)

        # build representation.
        representation = self._build_representation(self.config.representation, self.observation_space, self.config)

        # build actor network
        actor_input = dict(normalizer=self.normalize_fn,
                           initializer=self.initializer,
                           activation=self.activation,
                           device=self.device)
        if shared_representation:
            actor_input.update(dict(feature_dim=representation.output_shapes['state'][0],
                                    hidden_size=self.config.actor_hidden_size))
            if isinstance(self.action_space, gymnasium.spaces.Box):
                actor_input.update(dict(action_dim=self.action_space.shape[0],
                                        activation_action=ActivationFunctions[self.config.activation_action], ))
                actor = GaussianActorHead(**actor_input)
            elif isinstance(self.action_space, gymnasium.spaces.Discrete):
                actor_input.update(dict(action_dim=self.action_space.n))
                actor = CategoricalActorHead(**actor_input)
            else:
                raise NotImplementedError
        else:
            actor_input.update(dict(representation=representation,
                                    actor_hidden_size=self.config.actor_hidden_size,
                                    action_space=self.action_space))
            if isinstance(self.action_space, gymnasium.spaces.Box):
                actor_input.update(dict(activation_action=ActivationFunctions[self.config.activation_action], ))
                actor = GaussianActor(**actor_input)
            elif isinstance(self.action_space, gymnasium.spaces.Discrete):
                actor = CategoricalActor(**actor_input)
            else:
                raise NotImplementedError

        # build critic network and the RL model
        if shared_representation:
            critic = ValueHead(feature_dim=representation.output_shapes['state'][0],
                               hidden_size=self.config.critic_hidden_size,
                               normalizer=self.normalize_fn,
                               initializer=self.initializer,
                               activation=self.activation,
                               device=self.device)
            model = SharedActorCritic(representation=representation, actor=actor, critic=critic)
        else:
            critic = Critic(representation=deepcopy(representation),
                            critic_hidden_size=self.config.critic_hidden_size,
                            normalizer=self.normalize_fn,
                            initializer=self.initializer,
                            activation=self.activation,
                            device=self.device)
            model = ActorCritic(actor=actor, critic=critic)

        return model

    @property
    def auxiliary_info_shape(self):
        return {"old_logp": ()}

    def get_aux_info(self, policy_output: ActionOutput = None):
        """Returns auxiliary information.

        Parameters:
            policy_output (dict): The output information of the policy.

        Returns:
            aux_info (dict): The auxiliary information.
        """
        aux_info = {"old_logp": policy_output.log_probs}
        return aux_info

    def train(self, train_steps):
        train_info = {}
        obs = self.train_envs.buf_obs
        for _ in tqdm(range(train_steps)):
            self.obs_rms.update(obs)
            obs = self._process_observation(obs)
            policy_out = self.get_actions(obs, return_dists=False, return_logpi=True)
            env_actions = policy_out.env_actions
            value = policy_out.values
            if self.train_envs.data_backend == "numpy":
                env_actions = policy_out.env_actions.cpu().numpy()
            next_obs, rewards, terminated, truncated, infos = self.train_envs.step(env_actions)
            aux_info = self.get_aux_info(policy_out)

            self.callback.on_train_step(self.current_step, envs=self.train_envs, model=self.model,
                                        obs=obs, policy_out=policy_out, vals=value, next_obs=next_obs,
                                        rewards=rewards, terminated=terminated, truncated=truncated,
                                        infos=infos, aux_info=aux_info, train_steps=train_steps)

            # Actions that will be stored into the replay buffer
            buffer_actions = policy_out.env_actions if self.is_tensor_memory else env_actions
            self.returns = self.gamma * self.returns + rewards

            dones = terminated | truncated
            if self.train_envs.data_backend == "numpy":
                final_values = np.zeros_like(value)
            elif self.train_envs.data_backend == "torch":
                final_values = torch.zeros_like(value, device=self.device)
            else:
                raise NotImplementedError

            if "final_indices" in infos:
                final_indices = infos["final_indices"]

                self.ret_rms.update(self.returns[final_indices])
                self.returns[final_indices] = 0.0

                if self.compute_final_obs:
                    timeout_mask = ~terminated[final_indices]
                    timeout_indices = final_indices[timeout_mask]
                    if len(timeout_indices) > 0:
                        timeout_obs = infos["final_obs"][timeout_mask]
                        final_values[timeout_indices] = self.get_terminated_values(timeout_obs)

                if self.train_envs.data_backend == "torch":
                    final_indices = final_indices.cpu().numpy()
                    self.current_episode[final_indices] += 1

                episode_info = {
                    f"Episode-Steps/rank_{self.rank}": infos["episode_steps"][final_indices].mean(),
                    f"Train-Episode-Rewards/rank_{self.rank}": infos["episode_rewards"][final_indices].mean()
                }
                self.log_infos(episode_info, self.current_step)
                train_info.update(episode_info)
                self.callback.on_train_episode_info(envs=self.train_envs, policy=self.model)

            self.memory.store(
                obs, buffer_actions, self._process_reward(rewards), value, dones, final_values, aux_info
            )

            obs = deepcopy(next_obs)
            self.current_step += self.n_envs

            if self.memory.full:  # If the replay buffer is full, train the model, and finally clear the buffer.

                if self.train_envs.data_backend == "numpy":
                    indices = np.where(~dones)[0]  # Get environment indices that is not terminated.
                    last_values = np.zeros_like(value)
                elif self.train_envs.data_backend == "torch":
                    indices = torch.where(~dones)[0]
                    last_values = torch.zeros_like(value, device=self.device)
                else:
                    raise NotImplementedError

                if len(indices) > 0:
                    last_values[indices] = self.get_terminated_values(obs[indices])

                self.memory.finish_rollout(last_values)

                update_info = self.train_epochs(self.n_epochs)
                self.log_infos(update_info, self.current_step)
                train_info.update(update_info)
                self.callback.on_train_epochs_end(self.current_step, model=self.model, memory=self.memory,
                                                  current_episode=self.current_episode, train_steps=train_steps,
                                                  update_info=update_info)
                self.memory.clear()

            self.callback.on_train_step_end(self.current_step, envs=self.train_envs, policy=self.model,
                                            train_steps=train_steps, train_info=train_info)
        return train_info
