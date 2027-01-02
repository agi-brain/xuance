"""Group Relative Policy Optimization for single-agent rollouts."""

from argparse import Namespace
from contextlib import contextmanager
from copy import deepcopy
from numbers import Integral, Real

import numpy as np
import torch
from torch import Tensor, nn

from xuance.torch.learners import Learner
from xuance.torch.rl_models.modules import (
    CategoricalDistribution,
    DiagGaussianDistribution,
)


@contextmanager
def _preserve_eval_mode(module: nn.Module):
    """Temporarily evaluate a module, preserving mixed train/eval subtrees."""
    modes = {m: m.training for m in module.modules()}
    try:
        module.eval()
        yield
    finally:
        for m, training in modes.items():
            m.training = training


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)


def _validate_group_settings(group_size, adv_eps, zero_std_tol, adv_clip):
    _positive_integer("group_size", group_size)
    if not _finite_number(adv_eps) or adv_eps <= 0:
        raise ValueError("adv_eps must be finite and positive")
    if not _finite_number(zero_std_tol) or zero_std_tol < 0:
        raise ValueError("zero_std_tol must be finite and non-negative")
    if adv_clip is not None and (not _finite_number(adv_clip) or adv_clip <= 0):
        raise ValueError("adv_clip must be finite and positive")


def _center_group(values, n_segments, std_normalize, adv_eps, zero_std_tol, adv_clip):
    """Center pooled scores. Only standardization requires two or more segments."""
    # Even a mean of identical floating point numbers can differ from the input by an ulp.
    if np.all(values == values[0]):
        return np.zeros_like(values), float(values[0]), 0.0
    mean, std = values.mean(), values.std()
    centered = values - mean
    if std_normalize:
        if n_segments <= 1 or std < zero_std_tol:
            centered.fill(0.0)
        else:
            centered /= std + adv_eps
    if adv_clip is not None:
        np.clip(centered, -adv_clip, adv_clip, out=centered)
    return centered, float(mean), float(std)


def _group_stats(means, stds):
    return {
        "n_groups": len(means),
        "group_mean_return": float(np.mean(means)) if means else 0.0,
        "group_mean_std": float(np.mean(stds)) if stds else 0.0,
    }


def compute_group_advantages_from_returns(
    returns: np.ndarray,
    group_size: int,
    std_normalize: bool = True,
    adv_eps: float = 1e-8,
    zero_std_tol: float = 1e-8,
    adv_clip: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Center scalar trajectory returns in consecutive groups, including the final partial group."""
    _validate_group_settings(group_size, adv_eps, zero_std_tol, adv_clip)
    returns = np.asarray(returns, dtype=np.float64)
    if returns.ndim != 1 or not np.isfinite(returns).all():
        raise ValueError("returns must be a finite 1-D array")
    advantages = np.empty(returns.shape, dtype=np.float32)
    means, stds = [], []
    for start in range(0, len(returns), group_size):
        group = slice(start, start + group_size)
        values = returns[group]
        advantages[group], mean, std = _center_group(
            values, len(values), std_normalize, adv_eps, zero_std_tol, adv_clip
        )
        means.append(mean)
        stds.append(std)
    return advantages, _group_stats(means, stds)


def compute_group_relative_advantages(
    rewards: np.ndarray,
    dones: np.ndarray,
    group_size: int = 8,
    gamma: float = 0.99,
    std_normalize: bool = True,
    return_mode: str = "episode",
    adv_eps: float = 1e-8,
    adv_clip: float | None = None,
    zero_std_tol: float = 1e-8,
    initial_returns: np.ndarray | None = None,
    initial_lengths: np.ndarray | None = None,
    mask_incomplete_episodes: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute [env, time] advantages and returns, with discounted prefix state for the next rollout.

    Groups follow environment order and then time order. Episode mode gives each segment
    one vote. Reward-to-go mode pools all steps within a group of segments. A lone
    segment gets zero standardized advantages, but without standardization its steps
    retain their differences from the mean reward-to-go. In both modes
    incomplete tails form a separate population and never change completed group statistics.
    """
    _validate_group_settings(group_size, adv_eps, zero_std_tol, adv_clip)
    rewards = np.asarray(rewards, dtype=np.float64)
    dones = np.asarray(dones, dtype=bool)
    if rewards.ndim != 2 or rewards.shape != dones.shape or not rewards.size:
        raise ValueError("rewards and dones must have matching nonempty shapes (n_envs, horizon_size)")
    if not np.isfinite(rewards).all():
        raise ValueError("rewards must be finite")
    if return_mode not in ("episode", "rtg"):
        raise ValueError("return_mode must be 'episode' or 'rtg'")
    if not _finite_number(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")

    n_envs, horizon = rewards.shape
    carry_returns = np.zeros(n_envs, dtype=np.float64)
    carry_lengths = np.zeros(n_envs, dtype=np.int64)
    if initial_returns is not None:
        prior = np.asarray(initial_returns, dtype=np.float64)
        if prior.shape != (n_envs,) or not np.isfinite(prior).all():
            raise ValueError("initial_returns must be finite with shape (n_envs,)")
        carry_returns[:] = prior
    if initial_lengths is not None:
        lengths = np.asarray(initial_lengths)
        if (
            lengths.shape != (n_envs,)
            or not np.isfinite(lengths).all()
            or (lengths < 0).any()
            or (lengths != np.floor(lengths)).any()
        ):
            raise ValueError("initial_lengths must be non-negative integers with shape (n_envs,)")
        carry_lengths[:] = lengths

    returns = np.empty_like(rewards)
    advantages = np.zeros(rewards.shape, dtype=np.float32)
    complete, incomplete = [], []
    for e in range(n_envs):
        start = 0
        ends = (np.flatnonzero(dones[e]) + 1).tolist()
        if not dones[e, -1]:
            ends.append(horizon)
        for end in ends:
            segment = (e, slice(start, end))
            # The first reward-to-go also gives the discounted suffix of the episode.
            suffix = 0.0
            for t in range(end - 1, start - 1, -1):
                suffix = rewards[e, t] + gamma * suffix
                if return_mode == "rtg":
                    returns[e, t] = suffix
            total = carry_returns[e] + gamma ** int(carry_lengths[e]) * suffix
            if return_mode == "episode":
                returns[segment] = total
            if dones[e, end - 1]:
                complete.append(segment)
                carry_returns[e], carry_lengths[e] = 0.0, 0
            else:
                incomplete.append(segment)
                carry_returns[e] = total
                carry_lengths[e] += end - start
            start = end

    means, stds = [], []
    populations = [complete] if complete and mask_incomplete_episodes else [complete, incomplete]
    for segments in populations:
        for start in range(0, len(segments), group_size):
            group = segments[start : start + group_size]
            if return_mode == "episode":
                totals = np.array([returns[e, span.start] for e, span in group])
                scores, stats = compute_group_advantages_from_returns(
                    totals, group_size, std_normalize, adv_eps, zero_std_tol, adv_clip
                )
                for segment, score in zip(group, scores):
                    advantages[segment] = score
                means.append(stats["group_mean_return"])
                stds.append(stats["group_mean_std"])
            else:
                pooled = np.concatenate([returns[segment] for segment in group])
                scores, mean, std = _center_group(pooled, len(group), std_normalize, adv_eps, zero_std_tol, adv_clip)
                offset = 0
                for segment in group:
                    size = returns[segment].size
                    advantages[segment] = scores[offset : offset + size]
                    offset += size
                means.append(mean)
                stds.append(std)

    stats = _group_stats(means, stds)
    stats.update(
        n_complete_episodes=len(complete),
        n_incomplete_segments=len(incomplete),
        carry_returns=carry_returns,
        carry_lengths=carry_lengths,
    )
    return advantages, returns.astype(np.float32), stats


def compute_schulman_k3_kl(log_prob: Tensor, ref_log_prob: Tensor) -> Tensor:
    """Return bounded per-sample k3, treating the reference as a constant."""
    dtypes = (log_prob.dtype, ref_log_prob.dtype)
    dtype = torch.float64 if torch.float64 in dtypes else torch.float32
    limit = 10.0 if torch.float16 in dtypes else 20.0
    delta = (ref_log_prob.detach().to(dtype) - log_prob.to(dtype)).clamp(-limit, limit)
    return (delta.expm1() - delta).clamp_min(0.0)


def _coefficient(name, raw, *, allow_zero=False):
    if not _finite_number(raw) or (raw < 0 if allow_zero else raw <= 0):
        constraint = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {constraint}")
    return float(raw)


class GRPO_Learner(Learner):
    """Optimize a clipped actor objective with an optional frozen reference policy."""

    def __init__(self, config: Namespace, model: nn.Module, callback):
        super().__init__(config, model, callback)
        self.clip_range_low = _coefficient("clip_range", getattr(config, "clip_range", 0.2))
        self.clip_range_high = (
            self.clip_range_low
            if getattr(config, "clip_range_high", None) is None
            else _coefficient("clip_range_high", config.clip_range_high)
        )
        self.kl_beta = _coefficient("kl_beta", getattr(config, "kl_beta", 0.0), allow_zero=True)
        self.ent_coef = _coefficient("ent_coef", getattr(config, "ent_coef", 0.01), allow_zero=True)
        self.target_kl = (
            None if getattr(config, "target_kl", None) is None else _coefficient("target_kl", config.target_kl)
        )
        self.ref_update_interval = getattr(config, "ref_update_interval", 0)
        if (
            not isinstance(self.ref_update_interval, Integral)
            or isinstance(self.ref_update_interval, bool)
            or self.ref_update_interval < 0
        ):
            raise ValueError("ref_update_interval must be a non-negative integer")
        self.last_approx_kl = 0.0
        self.early_stop = False
        self.ref_sync_count = 0
        self.ref_model = self._make_reference() if self.kl_beta > 0 else None
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.learning_rate, eps=1e-5)
        if self.use_linear_lr_decay:
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.end_factor_lr_decay,
                total_iters=max(1, self.total_iters),
            )

    def estimate_total_iterations(self):
        for name in ("horizon_size", "parallels", "n_minibatch", "n_epochs"):
            _positive_integer(name, getattr(self.config, name, None))
        size = self.config.horizon_size * self.config.parallels
        batch = max(1, size // self.config.n_minibatch)
        batches = (size + batch - 1) // batch
        return max(1, (self.config.running_steps // size) * self.config.n_epochs * batches)

    def _make_reference(self):
        # A checkpoint can enable KL after training has begun. The actor head caches
        # the last batch's autograd tensors, which cannot be deep-copied.
        memo = {}
        for module in self.model.modules():
            dist = getattr(module, "policy_distribution", None)
            if isinstance(dist, (CategoricalDistribution, DiagGaussianDistribution)):
                memo[id(dist)] = type(dist)(dist.action_dim)
        return deepcopy(self.model, memo).to(self.device).requires_grad_(False).eval()

    def sync_ref_policy(self):
        """Refresh the frozen reference from the current policy when KL regularization is enabled."""
        if self.ref_model is not None:
            self.ref_model.load_state_dict(self.model.state_dict())
            self.ref_model.requires_grad_(False).eval()
            self.ref_sync_count += 1

    def get_extra_state(self) -> dict:
        state = {"ref_sync_count": int(self.ref_sync_count), "kl_beta": float(self.kl_beta)}
        if self.ref_model is not None:
            state["ref_policy_state_dict"] = {k: v.detach().clone() for k, v in self.ref_model.state_dict().items()}
        return state

    def load_extra_state(self, state: dict) -> None:
        count = state.get("ref_sync_count", 0)
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError("ref_sync_count must be a non-negative integer")
        self.kl_beta = _coefficient("kl_beta", state.get("kl_beta", self.kl_beta), allow_zero=True)
        self.ref_sync_count = int(count)
        if self.kl_beta == 0:
            self.ref_model = None
        else:
            if self.ref_model is None:
                self.ref_model = self._make_reference()
            weights = state.get("ref_policy_state_dict")
            self.ref_model.load_state_dict(self.model.state_dict() if weights is None else weights)
            self.ref_model.to(self.device).requires_grad_(False).eval()

    def update(self, **samples) -> dict:
        """Take one optimizer step and report whether the rollout's KL limit was exceeded."""
        obs = torch.as_tensor(samples["obs"], device=self.device)
        actions = torch.as_tensor(samples["actions"], device=self.device)
        advantages = torch.as_tensor(samples["advantages"], device=self.device).detach().reshape(-1)
        old_logp = torch.as_tensor(samples["aux_batch"]["old_logp"], device=self.device).detach().reshape(-1)
        info = self.callback.on_update_start(
            self.iterations + 1, policy=self.model, obs=obs, act=actions, advantages=advantages, old_logp=old_logp
        )

        # Match rollout-time dropout and batch normalization while retaining gradients.
        with _preserve_eval_mode(self.model):
            dist = self.model(obs).distributions
            log_prob = dist.log_prob(actions)
            entropy = dist.entropy().mean()
        ratio = (log_prob - old_logp).clamp(-20.0, 20.0).exp()
        low, high = 1.0 - self.clip_range_low, 1.0 + self.clip_range_high
        surrogate = ratio * advantages
        clipped = ratio.clamp(low, high) * advantages
        actor_loss = -torch.minimum(surrogate, clipped).mean()
        if self.kl_beta > 0 and self.ref_model is not None:
            with torch.no_grad(), _preserve_eval_mode(self.ref_model):
                ref_log_prob = self.ref_model(obs).distributions.log_prob(actions)
            kl_loss = compute_schulman_k3_kl(log_prob, ref_log_prob).mean()
        else:
            kl_loss = actor_loss.new_zeros(())
        loss = actor_loss - self.ent_coef * entropy + self.kl_beta * kl_loss
        self.optimizer.zero_grad()
        loss.backward()
        if self.use_grad_clip:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        self.iterations += 1
        if self.scheduler is not None:
            self.scheduler.step()
        if self.ref_model is not None and self.ref_update_interval and self.iterations % self.ref_update_interval == 0:
            self.sync_ref_policy()

        self.last_approx_kl = compute_schulman_k3_kl(log_prob.detach(), old_logp).mean().item()
        self.early_stop = bool(self.target_kl is not None and self.last_approx_kl > self.target_kl)
        metrics = {
            "actor_loss": actor_loss.item(),
            "entropy": entropy.item(),
            "kl_loss": kl_loss.item(),
            "approx_kl": self.last_approx_kl,
            "clip_ratio": ((ratio < low) | (ratio > high)).float().mean().item(),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }
        suffix = f"/rank_{self.rank}" if self.distributed_training else ""
        info.update({key + suffix: value for key, value in metrics.items()})
        info.update(
            self.callback.on_update_end(
                self.iterations,
                policy=self.model,
                info=info,
                a_dist=dist,
                log_prob=log_prob,
                ratio=ratio,
                surrogate1=clipped,
                surrogate2=surrogate,
                a_loss=actor_loss,
                e_loss=entropy,
                kl_loss=kl_loss,
                loss=loss,
            )
        )
        return info
