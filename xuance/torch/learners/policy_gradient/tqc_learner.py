"""
Truncated Quantile Critics (TQC)
Paper link: https://proceedings.mlr.press/v119/kuznetsov20a/kuznetsov20a.pdf
Implementation: Pytorch
"""
import numpy as np
from argparse import Namespace

import torch
from xuance.torch import Module, Tensor, nn
from xuance.torch.learners import Learner


def quantile_huber_loss(
        current_quantiles: Tensor,
        target_quantiles: Tensor,
        kappa: float = 1.0,
) -> Tensor:
    """Compute asymmetric quantile Huber loss between critic quantile predictions and truncated targets.

    Args:
        current_quantiles: Predicted quantiles with shape `(batch_size, n_critics, n_quantiles)`.
        target_quantiles: Truncated target quantiles with shape `(batch_size, n_target_quantiles)`.
        kappa: Huber threshold parameter (> 0).

    Returns:
        Scalar mean quantile Huber loss tensor.
    """
    if current_quantiles.ndim != 3:
        raise ValueError(f"Expected current_quantiles with 3 dims (B, N, M), got shape {tuple(current_quantiles.shape)}.")
    if target_quantiles.ndim != 2:
        raise ValueError(f"Expected target_quantiles with 2 dims (B, K), got shape {tuple(target_quantiles.shape)}.")
    if current_quantiles.shape[0] != target_quantiles.shape[0]:
        raise ValueError(
            f"Batch size mismatch: {current_quantiles.shape[0]} vs {target_quantiles.shape[0]}."
        )
    if kappa <= 0:
        raise ValueError(f"kappa must be positive, got {kappa}.")

    n_quantiles = current_quantiles.shape[-1]
    cum_prob = (
        torch.arange(n_quantiles, device=current_quantiles.device, dtype=current_quantiles.dtype) + 0.5
    ) / float(n_quantiles)
    cum_prob = cum_prob.view(1, 1, n_quantiles, 1)

    pairwise_delta = target_quantiles.unsqueeze(1).unsqueeze(1) - current_quantiles.unsqueeze(-1)
    abs_delta = torch.abs(pairwise_delta)
    huber_loss = torch.where(
        abs_delta <= kappa,
        0.5 * pairwise_delta.pow(2),
        kappa * (abs_delta - 0.5 * kappa),
    )
    quantile_weight = torch.abs(cum_prob - (pairwise_delta.detach() < 0).to(current_quantiles.dtype))
    return (quantile_weight * huber_loss / kappa).mean()


class TQC_Learner(Learner):
    """Learner for Truncated Quantile Critics (TQC)."""

    def __init__(self,
                 config: Namespace,
                 model: Module,
                 callback):
        super(TQC_Learner, self).__init__(config, model, callback)
        scheduler_iters = max(1, self.total_iters)
        self.optimizer = {
            'actor': torch.optim.Adam(self.model.actor.parameters(), self.config.learning_rate_actor),
            'critic': torch.optim.Adam(self.model.critic.parameters(), self.config.learning_rate_critic),
        }
        self.scheduler = {
            'actor': torch.optim.lr_scheduler.LinearLR(
                self.optimizer['actor'],
                start_factor=1.0,
                end_factor=self.end_factor_lr_decay,
                total_iters=scheduler_iters,
            ),
            'critic': torch.optim.lr_scheduler.LinearLR(
                self.optimizer['critic'],
                start_factor=1.0,
                end_factor=self.end_factor_lr_decay,
                total_iters=scheduler_iters,
            ),
        }

        self.tau = config.tau
        self.n_critics = int(getattr(config, "n_critics", getattr(self.model.critic, "n_critics", 5)))
        self.n_quantiles = int(getattr(config, "n_quantiles", getattr(self.model.critic, "n_quantiles", 25)))
        self.top_quantiles_to_drop_per_net = int(getattr(config, "top_quantiles_to_drop_per_net", 2))
        self.quantile_huber_kappa = float(getattr(config, "quantile_huber_kappa", 1.0))

        if hasattr(self.model.critic, "n_critics") and self.model.critic.n_critics != self.n_critics:
            raise ValueError(
                f"Config n_critics ({self.n_critics}) != critic.n_critics ({self.model.critic.n_critics})."
            )
        if hasattr(self.model.critic, "n_quantiles") and self.model.critic.n_quantiles != self.n_quantiles:
            raise ValueError(
                f"Config n_quantiles ({self.n_quantiles}) != critic.n_quantiles ({self.model.critic.n_quantiles})."
            )
        if self.top_quantiles_to_drop_per_net < 0:
            raise ValueError(
                f"top_quantiles_to_drop_per_net must be >= 0, got {self.top_quantiles_to_drop_per_net}."
            )

        total_quantiles = self.n_critics * self.n_quantiles
        total_drop = self.n_critics * self.top_quantiles_to_drop_per_net
        if total_drop >= total_quantiles:
            raise ValueError(
                f"Total dropped quantiles ({total_drop}) must be < total quantiles ({total_quantiles})."
            )
        self.n_target_quantiles = total_quantiles - total_drop

        self.use_automatic_entropy_tuning = config.use_automatic_entropy_tuning
        if self.use_automatic_entropy_tuning:
            target_entropy = getattr(config, "target_entropy", None)
            if target_entropy is None:
                self.target_entropy = float(-np.prod(model.actor.action_space.shape).item())
            else:
                self.target_entropy = float(target_entropy)
            self.log_alpha = nn.Parameter(torch.zeros(1, requires_grad=True, device=self.device))
            self.alpha = self.log_alpha.exp().detach()
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate_actor)
        else:
            self.alpha = float(config.alpha)

    def get_extra_state(self) -> dict:
        if not self.use_automatic_entropy_tuning:
            return {}
        return {
            "log_alpha": self.log_alpha.detach().clone(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
        }

    def load_extra_state(self, state: dict) -> None:
        if not self.use_automatic_entropy_tuning:
            return
        if "log_alpha" in state and state["log_alpha"] is not None:
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"].to(device=self.log_alpha.device, dtype=self.log_alpha.dtype))
            self.alpha = self.log_alpha.exp().detach()
        if "alpha_optimizer" in state and state["alpha_optimizer"] is not None:
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])

    def update(self, **samples):
        self.iterations += 1
        obs_batch = torch.as_tensor(samples['obs'], dtype=torch.float32, device=self.device)
        act_batch = torch.as_tensor(samples['actions'], dtype=torch.float32, device=self.device)
        next_batch = torch.as_tensor(samples['obs_next'], dtype=torch.float32, device=self.device)
        rew_batch = torch.as_tensor(samples['rewards'], dtype=torch.float32, device=self.device).reshape(-1, 1)
        ter_batch = torch.as_tensor(samples['terminals'], dtype=torch.float32, device=self.device).reshape(-1, 1)

        info = self.callback.on_update_start(
            self.iterations,
            model=self.model, obs=obs_batch, act=act_batch,
            next_obs=next_batch, rew=rew_batch.squeeze(-1), termination=ter_batch.squeeze(-1),
        )

        alpha = self.alpha.detach() if isinstance(self.alpha, Tensor) else self.alpha
        batch_size = obs_batch.shape[0]

        # Critic update using truncated mixture of target quantile atoms.
        with torch.no_grad():
            log_pi_next, target_quantiles = self.model.Qtarget(next_batch)
            sorted_quantiles, _ = torch.sort(target_quantiles.reshape(batch_size, -1), dim=-1)
            truncated_quantiles = sorted_quantiles[:, :self.n_target_quantiles]
            target_value = truncated_quantiles - alpha * log_pi_next.reshape(batch_size, 1)
            backup = rew_batch + (1.0 - ter_batch) * self.gamma * target_value

        current_quantiles = self.model.Qaction(obs_batch, act_batch)
        q_loss = quantile_huber_loss(current_quantiles, backup, kappa=self.quantile_huber_kappa)
        self.optimizer['critic'].zero_grad()
        q_loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.grad_clip_norm)
        self.optimizer['critic'].step()

        # Actor update: maximize mean across all critics and quantiles minus entropy penalty.
        critic_params = list(self.model.critic.parameters())
        prev_requires_grad = [p.requires_grad for p in critic_params]
        for p in critic_params:
            p.requires_grad_(False)
        try:
            log_pi, policy_quantiles = self.model.Qpolicy(obs_batch)
            policy_q = policy_quantiles.mean(dim=(1, 2))
            p_loss = (alpha * log_pi.reshape(-1) - policy_q).mean()
            self.optimizer['actor'].zero_grad()
            p_loss.backward()
            if self.use_grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), self.grad_clip_norm)
            self.optimizer['actor'].step()
        finally:
            for p, req in zip(critic_params, prev_requires_grad):
                p.requires_grad_(req)

        # Automatic entropy temperature update.
        if self.use_automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_pi.reshape(-1) + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp().detach()
        else:
            alpha_loss = torch.zeros((), device=self.device)

        if self.scheduler is not None:
            self.scheduler['actor'].step()
            self.scheduler['critic'].step()

        self.model.soft_update(self.tau)

        actor_lr = self.optimizer['actor'].state_dict()['param_groups'][0]['lr']
        critic_lr = self.optimizer['critic'].state_dict()['param_groups'][0]['lr']

        if self.distributed_training:
            info.update({
                f"Qloss/rank_{self.rank}": q_loss.item(),
                f"Ploss/rank_{self.rank}": p_loss.item(),
                f"Qvalue/rank_{self.rank}": policy_q.mean().item(),
                f"actor_lr/rank_{self.rank}": actor_lr,
                f"critic_lr/rank_{self.rank}": critic_lr,
            })
        else:
            info.update({
                "Qloss": q_loss.item(),
                "Ploss": p_loss.item(),
                "Qvalue": policy_q.mean().item(),
                "actor_lr": actor_lr,
                "critic_lr": critic_lr,
            })
        if self.use_automatic_entropy_tuning:
            alpha_val = float(self.alpha.item()) if isinstance(self.alpha, Tensor) else float(self.alpha)
            if self.distributed_training:
                info.update({
                    f"alpha_loss/rank_{self.rank}": alpha_loss.item(),
                    f"alpha/rank_{self.rank}": alpha_val,
                })
            else:
                info.update({
                    "alpha_loss": alpha_loss.item(),
                    "alpha": alpha_val,
                })

        info.update(self.callback.on_update_end(
            self.iterations,
            model=self.model, info=info,
            log_pi=log_pi, policy_quantiles=policy_quantiles,
            policy_q=policy_q, p_loss=p_loss,
            current_quantiles=current_quantiles,
            log_pi_next=log_pi_next, target_quantiles=target_quantiles,
            truncated_quantiles=truncated_quantiles, target_value=target_value,
            backup=backup, q_loss=q_loss,
            alpha_loss=alpha_loss, alpha=self.alpha,
        ))
        return info
