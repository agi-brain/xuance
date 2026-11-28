"""
Rainbow: Combining Improvements in Deep Reinforcement Learning
Paper link: https://ojs.aaai.org/index.php/AAAI/article/view/11796
Implementation: Pytorch
"""
from argparse import Namespace

import torch
from xuance.torch import Module
from xuance.torch.learners import Learner


def project_distribution(next_dist: torch.Tensor,
                         rewards: torch.Tensor,
                         terminals: torch.Tensor,
                         discounts: torch.Tensor,
                         supports: torch.Tensor,
                         v_min: float,
                         v_max: float,
                         delta_z: float) -> torch.Tensor:
    """Project the n-step target return distribution onto fixed C51 atoms."""
    atom_num = supports.shape[0]
    t_z = rewards.unsqueeze(1) + (1.0 - terminals.unsqueeze(1)) * discounts.unsqueeze(1) * supports.unsqueeze(0)
    t_z = t_z.clamp(v_min, v_max)
    b = (t_z - v_min) / delta_z
    l = b.floor().long()
    u = b.ceil().long()

    # Handle exact-atom hits so probability mass is preserved cleanly at boundaries and interior atoms.
    l[(u > 0) & (l == u)] -= 1
    u[(l < (atom_num - 1)) & (l == u)] += 1

    target_dist = torch.zeros_like(next_dist)
    target_dist.scatter_add_(1, l, next_dist * (u.float() - b))
    target_dist.scatter_add_(1, u, next_dist * (b - l.float()))
    return target_dist


class RainbowDQN_Learner(Learner):
    """Learner for Rainbow DQN with Double Q-learning, n-step C51 projection, and PER weights."""

    def __init__(self,
                 config: Namespace,
                 model: Module,
                 callback):
        super(RainbowDQN_Learner, self).__init__(config, model, callback)
        adam_eps = getattr(config, "adam_eps", 1.5e-4)
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.config.learning_rate, eps=adam_eps)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1.0,
            end_factor=self.end_factor_lr_decay,
            total_iters=max(1, self.total_iters),
        )
        self.sync_frequency = config.sync_frequency
        self.atom_num = self.model.atom_num
        self.n_step = getattr(config, "n_step", 3)

    def update(self, **samples):
        self.iterations += 1
        obs_batch = torch.as_tensor(samples['obs'], device=self.device)
        act_batch = torch.as_tensor(samples['actions'], dtype=torch.int64, device=self.device)
        next_batch = torch.as_tensor(samples['obs_next'], device=self.device)
        rew_batch = torch.as_tensor(samples['rewards'], dtype=torch.float32, device=self.device)
        ter_batch = torch.as_tensor(samples['terminals'], dtype=torch.float32, device=self.device)

        discounts = samples.get('discounts')
        if discounts is not None:
            discount_batch = torch.as_tensor(discounts, dtype=torch.float32, device=self.device)
        else:
            discount_batch = torch.full_like(rew_batch, self.gamma ** self.n_step)

        weights = samples.get('weights')
        if weights is not None:
            weight_batch = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        else:
            weight_batch = torch.ones_like(rew_batch)

        info = self.callback.on_update_start(
            self.iterations,
            model=self.model,
            obs=obs_batch,
            act=act_batch,
            next_obs=next_batch,
            rew=rew_batch,
            termination=ter_batch,
        )

        self.model.train()
        self.model.reset_noise()

        eval_probs, eval_log_probs = self.model.forward_log_probs(obs_batch)
        act_idx = act_batch.view(-1, 1, 1).expand(-1, 1, self.atom_num)
        current_log_dist = eval_log_probs.gather(1, act_idx).squeeze(1)
        predict_q = (eval_probs * self.model.supports).sum(dim=-1).gather(1, act_batch.view(-1, 1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.model(next_batch).actions
            target_probs = self.model.target(next_batch).values
            next_act_idx = next_actions.view(-1, 1, 1).expand(-1, 1, self.atom_num)
            next_dist = target_probs.gather(1, next_act_idx).squeeze(1)
            target_dist = project_distribution(
                next_dist=next_dist,
                rewards=rew_batch,
                terminals=ter_batch,
                discounts=discount_batch,
                supports=self.model.supports,
                v_min=self.model.v_min,
                v_max=self.model.v_max,
                delta_z=self.model.delta_z,
            )

        elementwise_loss = -(target_dist * current_log_dist).sum(dim=-1)
        loss = (weight_batch * elementwise_loss).mean()

        target_entropy = -(target_dist * torch.log(target_dist.clamp_min(1e-8))).sum(dim=-1)
        priorities = (elementwise_loss.detach() - target_entropy).clamp_min(0.0).cpu().numpy()

        self.optimizer.zero_grad()
        loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        # Hard update for target network.
        if self.iterations % self.sync_frequency == 0:
            self.model.copy_target()

        lr = self.optimizer.state_dict()['param_groups'][0]['lr']
        if self.distributed_training:
            info.update({
                f"Qloss/rank_{self.rank}": loss.item(),
                f"predictQ/rank_{self.rank}": predict_q.mean().item(),
                f"learning_rate/rank_{self.rank}": lr,
            })
        else:
            info.update({
                "Qloss": loss.item(),
                "predictQ": predict_q.mean().item(),
                "learning_rate": lr,
            })

        info.update(self.callback.on_update_end(
            self.iterations,
            model=self.model,
            info=info,
            eval_probs=eval_probs,
            target_probs=target_probs,
            target_dist=target_dist,
            predict_q=predict_q,
            priorities=priorities,
            loss=loss,
        ))
        return priorities, info
