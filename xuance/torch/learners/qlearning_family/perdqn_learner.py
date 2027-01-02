"""
DQN with Prioritized Experience Replay (PER-DQN)
Paper link: https://arxiv.org/pdf/1511.05952.pdf
Implementation: Pytorch
"""
from argparse import Namespace

import torch
from xuance.torch import Module
from xuance.torch.learners import Learner


class PerDQN_Learner(Learner):
    def __init__(self,
                 config: Namespace,
                 model: Module,
                 callback):
        super(PerDQN_Learner, self).__init__(config, model, callback)
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.config.learning_rate, eps=1e-5)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer,
                                                           start_factor=1.0,
                                                           end_factor=self.end_factor_lr_decay,
                                                           total_iters=self.total_iters)
        self.sync_frequency = config.sync_frequency
        self.n_actions = self.model.n_actions

    def update(self, **samples):
        self.iterations += 1
        obs_batch = torch.as_tensor(samples['obs'], device=self.device)
        act_batch = torch.as_tensor(samples['actions'], dtype=torch.int64, device=self.device)
        next_batch = torch.as_tensor(samples['obs_next'], device=self.device)
        rew_batch = torch.as_tensor(samples['rewards'], device=self.device)
        ter_batch = torch.as_tensor(samples['terminals'], dtype=torch.float, device=self.device)
        info = self.callback.on_update_start(self.iterations,
                                             model=self.model, obs=obs_batch, act=act_batch,
                                             next_obs=next_batch, rew=rew_batch, termination=ter_batch)

        evalQ = self.model(obs_batch).values

        predictQ = evalQ.gather(-1, act_batch.unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            nextQ = self.model.target(next_batch).values.amax(dim=-1)
            targetQ = rew_batch + self.gamma * (1 - ter_batch) * nextQ

        td_error = targetQ - predictQ

        # Importance-sampling weights.
        weights = torch.as_tensor(samples["weights"], dtype=predictQ.dtype, device=self.device)

        # Weighted TD loss.
        loss = (weights.reshape_as(td_error) * td_error.square()).mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        # hard update for target network
        if self.iterations % self.sync_frequency == 0:
            self.model.copy_target()
        lr = self.optimizer.param_groups[0]["lr"]

        if self.distributed_training:
            info.update({
                f"Qloss/rank_{self.rank}": loss.item(),
                f"learning_rate/rank_{self.rank}": lr,
                f"predictQ/rank_{self.rank}": predictQ.mean().item()
            })
        else:
            info.update({
                "Qloss": loss.item(),
                "learning_rate": lr,
                "predictQ": predictQ.mean().item()
            })
        info.update(self.callback.on_update_end(self.iterations,
                                                model=self.model, info=info,
                                                evalQ=evalQ, predictQ=predictQ, targetQ=targetQ, td_error=td_error,
                                                loss=loss))

        return td_error.detach().abs().cpu().numpy(), info
