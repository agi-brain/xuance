"""Critic-free Group Relative Policy Optimization."""

from argparse import Namespace

import numpy as np
import torch
from gymnasium.spaces import Box, Dict, Discrete, Space, flatten, flatten_space
from tqdm import tqdm

from xuance.common import BaseCallback, DummyOnPolicyBuffer
from xuance.environment import DummyVecEnv, SubprocVecEnv
from xuance.torch.agents import OnPolicyAgent
from xuance.torch.learners.policy_gradient.grpo_learner import (
    _finite_number,
    _positive_integer,
    _preserve_eval_mode,
    _validate_group_settings,
    compute_group_relative_advantages,
)
from xuance.torch.rl_models import CategoricalActor, GaussianActor
from xuance.torch.rl_models.architectures import VanillaPolicyGradient
from xuance.torch.rl_models.modules import ActionOutput, split_distributions
from xuance.torch.utils import ActivationFunctions, TensorOnPolicyBuffer


def _numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _env_actions(envs, actions):
    # An environment may clip its input in place. Keep the sampled actions paired with old_logp.
    return _numpy(actions).copy() if getattr(envs, "data_backend", "numpy") == "numpy" else actions.clone()


def _observation_rows(obs):
    """Unbatch a nested dictionary in preparation for Gymnasium's single-observation flatten."""
    if not isinstance(obs, dict):
        return _numpy(obs)
    columns = [_observation_rows(value) for value in obs.values()]
    return (dict(zip(obs, row)) for row in zip(*columns, strict=True))


def _reset_observation(obs, i, reset):
    if isinstance(obs, dict):
        for key in obs:
            _reset_observation(obs[key], i, reset[key])
    elif torch.is_tensor(obs):
        obs[i] = torch.as_tensor(reset, device=obs.device)
    else:
        obs[i] = reset


class _EpisodeTracker:
    """Unify auto-reset and per-worker reports, counting missing worker statistics locally."""

    def __init__(self, n_envs):
        self.steps = np.zeros(n_envs, dtype=np.int64)
        self.scores = np.zeros(n_envs, dtype=np.float64)

    @staticmethod
    def _reported(values, local, indices):
        """Accept statistics for all workers or only the workers that just finished."""
        if values is None:
            return local[indices]
        values = _numpy(values).reshape(-1)
        if values.size == local.size:
            return values[indices]
        return values if values.size == len(indices) else local[indices]

    def update(self, envs, obs, rewards, dones, infos):
        self.steps += 1
        self.scores += _numpy(rewards).reshape(-1)
        indices = np.flatnonzero(_numpy(dones))
        if isinstance(infos, dict):
            if not indices.size:
                return []
            if infos.get("final_indices") is not None:
                reported = _numpy(infos["final_indices"]).reshape(-1)
                if np.array_equal(np.sort(reported), indices):
                    indices = reported.astype(np.intp)
            steps = self._reported(infos.get("episode_steps"), self.steps, indices)
            scores = self._reported(infos.get("episode_rewards"), self.scores, indices)
            completed = [(int(i), int(n), float(s)) for i, n, s in zip(indices, steps, scores)]
            self.steps[indices], self.scores[indices] = 0, 0.0
            return completed

        completed = []
        for i in indices:
            info = infos[i]
            if "reset_obs" in info:
                _reset_observation(obs, i, info["reset_obs"])
                if hasattr(envs, "buf_obs") and envs.buf_obs is not obs:
                    _reset_observation(envs.buf_obs, i, info["reset_obs"])
            completed.append(
                (int(i), int(info.get("episode_step", self.steps[i])), float(info.get("episode_score", self.scores[i])))
            )
            self.steps[i], self.scores[i] = 0, 0.0
        return completed


class GRPO_Agent(OnPolicyAgent):
    """Collect vectorized rollouts and optimize an actor using relative trajectory returns.

    Args:
        config: Algorithm, environment and logging settings.
        envs: Training environments. For inference, provide both spaces instead.
        observation_space: Observation space when training environments are absent.
        action_space: Discrete or Box action space when training environments are absent.
        callback: Optional training and evaluation hooks.
    """

    def __init__(
        self,
        config: Namespace,
        envs: DummyVecEnv | SubprocVecEnv | None = None,
        observation_space: Space | None = None,
        action_space: Space | None = None,
        callback: BaseCallback | None = None,
    ):
        for name in ("n_epochs", "n_minibatch", "horizon_size"):
            _positive_integer(name, getattr(config, name, None))
        n_envs = envs.num_envs if envs is not None else config.parallels
        _positive_integer("parallels", n_envs)
        self.group_size = getattr(config, "group_size", max(2, n_envs))
        self.std_normalize = getattr(config, "std_normalize", True)
        self.mask_incomplete_episodes = getattr(config, "mask_incomplete_episodes", False)
        for name in ("std_normalize", "mask_incomplete_episodes"):
            if type(getattr(self, name)) not in (bool, np.bool_):
                raise ValueError(f"{name} must be a boolean")
        self.return_mode = getattr(config, "return_mode", "episode")
        self.adv_eps = getattr(config, "adv_eps", 1e-8)
        self.zero_std_tol = getattr(config, "zero_std_tol", 1e-8)
        self.adv_clip = getattr(config, "adv_clip", None)
        _validate_group_settings(self.group_size, self.adv_eps, self.zero_std_tol, self.adv_clip)
        if self.return_mode not in ("episode", "rtg"):
            raise ValueError("return_mode must be 'episode' or 'rtg'")
        if not _finite_number(config.gamma) or not 0 <= config.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")

        # The base agent initializes normalization before the model. Give both the same
        # flat space without changing the environment's declared observation space.
        space = envs.observation_space if envs is not None else observation_space
        self._dict_space = space if isinstance(space, Dict) else None
        init_envs = envs
        if self._dict_space is not None:
            observation_space = flatten_space(space)
            if not isinstance(observation_space, Box):
                raise ValueError("GRPO requires a flattenable Dict observation space")
            if envs is not None:
                init_envs = Namespace(
                    reset=envs.reset,
                    num_envs=n_envs,
                    max_episode_steps=envs.max_episode_steps,
                    observation_space=observation_space,
                    action_space=envs.action_space,
                )
        super().__init__(config, init_envs, observation_space, action_space, callback)
        self.train_envs = envs
        self._carry_returns = np.zeros(self.n_envs, dtype=np.float64)
        self._carry_lengths = np.zeros(self.n_envs, dtype=np.int64)
        self._episodes = _EpisodeTracker(self.n_envs)
        self.model = self._build_model()
        self.memory = self._build_memory(self.auxiliary_info_shape)
        # Custom vector environments can have a different worker count from the preset.
        self.config.parallels = self.n_envs
        self.learner = self._build_learner(self.config, self.model, self.callback)

    def _build_model(self) -> VanillaPolicyGradient:
        representation = self._build_representation(self.config.representation, self.observation_space, self.config)
        kwargs = {
            "representation": representation,
            "actor_hidden_size": self.config.actor_hidden_size,
            "action_space": self.action_space,
            "normalizer": self.normalize_fn,
            "initializer": self.initializer,
            "activation": self.activation,
            "device": self.device,
        }
        if isinstance(self.action_space, Discrete):
            actor = CategoricalActor(**kwargs)
        elif isinstance(self.action_space, Box):
            if len(self.action_space.shape) != 1:
                raise ValueError("GRPO requires a one-dimensional Box action space")
            activation = getattr(self.config, "activation_action", None)
            actor = GaussianActor(
                **kwargs, activation_action=None if activation is None else ActivationFunctions[activation]
            )
            if getattr(self.config, "initial_log_std", None) is not None:
                log_std = self.config.initial_log_std
                # Normal.log_prob squares the scale, so a finite log_std alone is insufficient.
                limits = torch.finfo(actor.actor_head.log_std.dtype)
                if not _finite_number(log_std) or not np.log(limits.tiny) < 2 * log_std < np.log(limits.max):
                    raise ValueError("initial_log_std must yield a finite, positive variance")
                torch.nn.init.constant_(actor.actor_head.log_std, float(log_std))
        else:
            raise NotImplementedError(f"GRPO supports Discrete and Box actions, got {self.action_space}")
        return VanillaPolicyGradient(actor=actor)

    def _build_memory(self, auxiliary_info_shape=None):
        self.buffer_size = self.n_envs * self.horizon_size
        self.batch_size = max(1, self.buffer_size // self.n_minibatch)
        # Minibatch normalization would change the group baseline and unmask zero advantages.
        kwargs = {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "auxiliary_shape": auxiliary_info_shape,
            "n_envs": self.n_envs,
            "horizon_size": self.horizon_size,
            "use_gae": False,
            "use_advnorm": False,
            "gamma": self.gamma,
            "gae_lam": self.gae_lam,
        }
        if self.is_tensor_memory:
            return TensorOnPolicyBuffer(**kwargs, device=self.device)
        return DummyOnPolicyBuffer(**kwargs)

    @property
    def auxiliary_info_shape(self):
        return {"old_logp": ()}

    def get_aux_info(self, policy_output: ActionOutput) -> dict:
        return {"old_logp": policy_output.log_probs}

    def _for_memory(self, x):
        if isinstance(x, np.ndarray) and any(stride < 0 for stride in x.strides):
            x = x.copy()
        return torch.as_tensor(x, device=self.device) if self.is_tensor_memory else _numpy(x)

    def _observations(self, obs):
        """Convert a vector batch to the same float32 features used by the rollout buffer."""
        if self._dict_space is not None:
            obs = np.stack([flatten(self._dict_space, row) for row in _observation_rows(obs)])
        obs = self._for_memory(obs)
        return obs.float() if self.is_tensor_memory else obs.astype(np.float32, copy=False)

    @torch.no_grad()
    def get_actions(self, observations, deterministic=False, return_dists=False, return_logpi=False) -> ActionOutput:
        """Sample actions and optionally retain their behavior log probabilities."""
        if isinstance(observations, dict) or (
            isinstance(observations, np.ndarray)
            and (observations.dtype == object or not observations.flags.c_contiguous)
        ):
            observations = self._observations(observations)
        with _preserve_eval_mode(self.model):
            dist = self.model(observations).distributions
            actions = dist.deterministic_sample() if deterministic else dist.stochastic_sample()
            log_pi = self._for_memory(dist.log_prob(actions)) if return_logpi else None
            dists = split_distributions(dist) if return_dists else None
        # The shared on-policy buffer has required value slots, unused by GRPO.
        values = (
            torch.zeros(len(actions), device=self.device)
            if self.is_tensor_memory
            else np.zeros(len(actions), dtype=np.float32)
        )
        return ActionOutput(actions=actions, values=values, distributions=dists, log_probs=log_pi)

    def _finalize_rollout_advantages(self) -> dict:
        advantages, returns, stats = compute_group_relative_advantages(
            _numpy(self.memory.rewards),
            _numpy(self.memory.dones),
            group_size=self.group_size,
            gamma=self.gamma,
            std_normalize=self.std_normalize,
            return_mode=self.return_mode,
            adv_eps=self.adv_eps,
            adv_clip=self.adv_clip,
            zero_std_tol=self.zero_std_tol,
            initial_returns=self._carry_returns,
            initial_lengths=self._carry_lengths,
            mask_incomplete_episodes=self.mask_incomplete_episodes,
        )
        self._carry_returns = stats["carry_returns"]
        self._carry_lengths = stats["carry_lengths"]
        self.memory.advantages[:] = self._for_memory(advantages)
        self.memory.returns[:] = self._for_memory(returns)
        return {
            key: stats[key]
            for key in ("group_mean_return", "group_mean_std", "n_complete_episodes", "n_incomplete_segments")
        }

    def train_epochs(self, n_epochs: int = 1) -> dict:
        """Shuffle transitions each epoch and stop this rollout when its KL budget is exceeded."""
        indices = np.arange(self.buffer_size)
        info = {}
        for epoch in range(1, n_epochs + 1):
            np.random.shuffle(indices)
            for start in range(0, self.buffer_size, self.batch_size):
                samples = self.memory.sample(indices[start : start + self.batch_size])
                info = self.learner.update(**samples)
                if getattr(self.learner, "early_stop", False):
                    info["early_stop_epoch"] = epoch
                    return info
        return info

    def train(self, train_steps: int) -> dict:
        """Collect vector steps, retaining partially filled rollouts across calls."""
        train_info = {}
        envs = self.train_envs
        obs = envs.buf_obs
        for _ in tqdm(range(train_steps)):
            obs = self._observations(obs)
            self.obs_rms.update(obs)
            obs = self._process_observation(obs)
            # Some vector environments overwrite their observation storage during step().
            if not self.use_obsnorm:
                obs = obs.clone() if self.is_tensor_memory else obs.copy()
            out = self.get_actions(obs, return_logpi=True)
            next_obs, rewards, terminals, truncations, infos = envs.step(_env_actions(envs, out.actions))
            aux = self.get_aux_info(out)
            self.callback.on_train_step(
                self.current_step,
                envs=envs,
                model=self.model,
                obs=obs,
                policy_out=out,
                vals=out.values,
                next_obs=next_obs,
                rewards=rewards,
                terminals=terminals,
                truncations=truncations,
                infos=infos,
                aux_info=aux,
                train_steps=train_steps,
            )
            dones = (terminals | truncations).reshape(self.n_envs)
            reward_batch = self._for_memory(rewards).reshape(self.n_envs)
            self.memory.store(
                obs,
                self._for_memory(out.actions),
                self._process_reward(reward_batch),
                out.values,
                self._for_memory(dones),
                out.values,
                aux,
            )
            self.returns = self.gamma * self.returns + reward_batch
            obs = next_obs
            completed = self._episodes.update(envs, obs, rewards, dones, infos)
            self.current_step += self.n_envs
            if completed:
                indices, steps, scores = zip(*completed)
                indices = list(indices)
                self.ret_rms.update(self.returns[indices])
                self.returns[indices] = 0.0
                self.current_episode[indices] += 1
                episode_info = {
                    f"Episode-Steps/rank_{self.rank}": float(np.mean(steps)),
                    f"Train-Episode-Rewards/rank_{self.rank}": float(np.mean(scores)),
                }
                self.log_infos(episode_info, self.current_step)
                train_info.update(episode_info)
                for i in indices:
                    self.callback.on_train_episode_info(
                        envs=envs,
                        model=self.model,
                        env_id=i,
                        infos=infos,
                        rank=self.rank,
                        use_wandb=self.use_wandb,
                        current_step=self.current_step,
                        current_episode=self.current_episode,
                        train_steps=train_steps,
                    )

            if self.memory.full:
                update_info = self._finalize_rollout_advantages()
                update_info.update(self.train_epochs(self.n_epochs))
                self.log_infos(update_info, self.current_step)
                train_info.pop("early_stop_epoch", None)
                train_info.update(update_info)
                self.callback.on_train_epochs_end(
                    self.current_step,
                    model=self.model,
                    memory=self.memory,
                    current_episode=self.current_episode,
                    train_steps=train_steps,
                    update_info=update_info,
                )
                self.memory.clear()
            self.callback.on_train_step_end(
                self.current_step, envs=envs, model=self.model, train_steps=train_steps, train_info=train_info
            )
        return train_info

    def test(self, test_episodes, deterministic_policy=True, test_envs=None, close_envs=True) -> list:
        """Evaluate exactly the requested number of episodes using fixed observation statistics."""
        _positive_integer("test_episodes", test_episodes)
        if test_envs is None:
            raise ValueError("test_envs must be provided for evaluation")
        try:
            with _preserve_eval_mode(self.model):
                return self._evaluate(test_envs, test_episodes, deterministic_policy)
        finally:
            if close_envs:
                test_envs.close()

    def _evaluate(self, envs, test_episodes, deterministic):
        episodes = _EpisodeTracker(envs.num_envs)
        scores, step, best_score = [], 0, -np.inf
        record = self.render and self.config.render_mode == "rgb_array"
        videos, best_video, images = [[] for _ in range(envs.num_envs)], [], None
        obs, _ = envs.reset()
        while len(scores) < test_episodes:
            if record:
                images = envs.render(self.config.render_mode)
                for video, frame in zip(videos, images):
                    video.append(frame)
            obs = self._process_observation(self._observations(obs))
            out = self.get_actions(obs, deterministic=deterministic)
            next_obs, rewards, terminals, truncations, infos = envs.step(_env_actions(envs, out.actions))
            self.callback.on_test_step(
                envs=envs,
                model=self.model,
                images=images,
                obs=obs,
                policy_out=out,
                next_obs=next_obs,
                rewards=rewards,
                terminals=terminals,
                truncations=truncations,
                infos=infos,
                current_train_step=self.current_step,
                current_step=step,
                current_episode=len(scores),
            )
            step += envs.num_envs
            obs = next_obs
            for i, _, score in episodes.update(envs, obs, rewards, terminals | truncations, infos):
                scores.append(score)
                if score > best_score:
                    best_score, best_video = score, videos[i]
                videos[i] = []
                if len(scores) == test_episodes:
                    break
        if best_video:
            video = np.asarray([best_video], dtype=np.uint8).transpose(0, 1, 4, 2, 3)
            self.log_videos({"Videos_Test": video}, fps=self.fps, x_index=self.current_step)
        if scores:
            self.log_infos(
                {
                    "Test-Episode-Rewards/Mean-Score": float(np.mean(scores)),
                    "Test-Episode-Rewards/Std-Score": float(np.std(scores)),
                },
                self.current_step,
            )
        self.callback.on_test_end(
            envs=envs,
            model=self.model,
            current_train_step=self.current_step,
            current_step=step,
            current_episode=len(scores),
            scores=scores,
            best_score=best_score,
        )
        return scores

    def _get_agent_state(self) -> dict:
        state = {
            "carry_returns": self._carry_returns.copy(),
            "carry_lengths": self._carry_lengths.copy(),
            "episode_steps": self._episodes.steps.copy(),
            "episode_scores": self._episodes.scores.copy(),
        }
        # Carry is updated only at rollout boundaries. Keep any intervening transitions
        # so a checkpoint between train() calls does not silently drop their rewards.
        size = self.memory.size
        if size and not self.memory.full:
            state["partial_rollout"] = {
                name: _numpy(data[:, :size]).copy() for name, data in self._rollout_fields().items()
            }
        return state

    def _rollout_fields(self):
        return {
            "observations": self.memory.observations,
            "actions": self.memory.actions,
            "rewards": self.memory.rewards,
            "dones": self.memory.dones,
            "old_logp": self.memory.auxiliary_infos["old_logp"],
        }

    def _load_agent_state(self, state: dict) -> None:
        self.memory.clear()
        for name, target in (
            ("carry_returns", self._carry_returns),
            ("carry_lengths", self._carry_lengths),
            ("episode_steps", self._episodes.steps),
            ("episode_scores", self._episodes.scores),
        ):
            target.fill(0)
            if name in state:
                saved = np.asarray(state[name])
                count = min(self.n_envs, len(saved))
                target[:count] = saved[:count]
        partial = state.get("partial_rollout")
        if partial:
            workers, size = partial["rewards"].shape
            if workers == self.n_envs and size < self.horizon_size:
                for name, target in self._rollout_fields().items():
                    target[:, :size] = self._for_memory(partial[name])
                self.memory.ptr = self.memory.size = size
