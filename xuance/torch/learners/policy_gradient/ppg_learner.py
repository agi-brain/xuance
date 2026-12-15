"""
Phasic Policy Gradient (PPG)
Paper link: http://proceedings.mlr.press/v139/cobbe21a/cobbe21a.pdf
Implementation: Pytorch
"""
from argparse import Namespace

import torch
from xuance.torch import Module, nn
from xuance.torch.learners import Learner
from xuance.torch.rl_models.modules import merge_distributions


class PPG_Learner(Learner):
    def __init__(self,
                 config: Namespace,
                 model: Module,
                 callback):
        super(PPG_Learner, self).__init__(config, model, callback)
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.config.learning_rate, eps=1e-5)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer,
                                                           start_factor=1.0,
                                                           end_factor=self.end_factor_lr_decay,
                                                           total_iters=self.total_iters)
        self.mse_loss = nn.MSELoss()
        self.ent_coef = config.ent_coef
        self.clip_range = config.clip_range
        self.kl_beta = config.kl_beta
        self.policy_iterations = 0
        self.value_iterations = 0

    def get_extra_state(self) -> dict:
        return {
            "policy_iterations": int(self.policy_iterations),
            "value_iterations": int(self.value_iterations),
        }

    def load_extra_state(self, state: dict) -> None:
        if "policy_iterations" in state and state["policy_iterations"] is not None:
            self.policy_iterations = int(state["policy_iterations"])
        if "value_iterations" in state and state["value_iterations"] is not None:
            self.value_iterations = int(state["value_iterations"])

    def estimate_total_iterations(self):
        """Estimated total number of training iterations"""
        buffer_size = self.config.horizon_size * self.config.parallels
        update_times = self.config.running_steps // buffer_size
        total_iters = update_times * self.config.n_epochs * self.config.n_minibatch
        return total_iters

    def update_actor(self, **samples):
        self.policy_iterations += 1
        obs_batch = torch.as_tensor(samples['obs'], device=self.device)
        act_batch = torch.as_tensor(samples['actions'], device=self.device)
        adv_batch = torch.as_tensor(samples['advantages'], device=self.device)
        old_dist = merge_distributions(samples['aux_batch']['old_dist'])
        old_logp_batch = old_dist.log_prob(act_batch).detach()
        info = self.callback.on_update_start(self.iterations, method="update_model",
                                             model=self.model, obs=obs_batch, act=act_batch, advantages=adv_batch,
                                             old_dist=old_dist, old_logp=old_logp_batch)

        a_dist = self.model.actor(obs_batch).distributions
        log_prob = a_dist.log_prob(act_batch)
        # ppo-clip core implementations 
        ratio = (log_prob - old_logp_batch).exp().float()
        surrogate1 = ratio.clamp(1.0 - self.clip_range, 1.0 + self.clip_range) * adv_batch
        surrogate2 = adv_batch * ratio
        a_loss = -torch.minimum(surrogate1, surrogate2).mean()
        e_loss = a_dist.entropy().mean()
        loss = a_loss - self.ent_coef * e_loss
        self.optimizer.zero_grad()
        loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        # Logger
        lr = self.optimizer.state_dict()['param_groups'][0]['lr']
        cr = ((ratio < 1 - self.clip_range).sum() + (ratio > 1 + self.clip_range).sum()) / ratio.shape[0]

        if self.distributed_training:
            info.update({
                f"actor-loss/rank_{self.rank}": a_loss.item(),
                f"entropy/rank_{self.rank}": e_loss.item(),
                f"learning_rate/rank_{self.rank}": lr,
                f"clip_ratio/rank_{self.rank}": cr,
            })
        else:
            info.update({
                "actor-loss": a_loss.item(),
                "entropy": e_loss.item(),
                "learning_rate": lr,
                "clip_ratio": cr,
            })
        info.update(self.callback.on_update_end(self.iterations, method="update_model",
                                                model=self.model, info=info,
                                                a_dist=a_dist, log_prob=log_prob,
                                                ratio=ratio, surrogate1=surrogate1, surrogate2=surrogate2,
                                                a_loss=a_loss, e_loss=e_loss, loss=loss))
        return info

    def update_critic(self, **samples):
        self.value_iterations += 1
        obs_batch = torch.as_tensor(samples['obs'], device=self.device)
        ret_batch = torch.as_tensor(samples['returns'], device=self.device)
        info = self.callback.on_update_start(self.iterations, method="update_critic",
                                             model=self.model, obs=obs_batch, returns=ret_batch)

        v_pred = self.model.critic(obs_batch).values
        loss = self.mse_loss(v_pred, ret_batch)
        self.optimizer.zero_grad()
        loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        if self.distributed_training:
            info.update({f"critic-loss/rank_{self.rank}": loss.item()})
        else:
            info.update({"critic-loss": loss.item()})
        info.update(self.callback.on_update_end(self.iterations, method="update_critic",
                                                model=self.model, info=info, v_pred=v_pred,
                                                loss=loss))
        return info

    def update_auxiliary_critic(self, **samples):
        obs_batch = torch.as_tensor(samples['obs'], device=self.device)
        ret_batch = torch.as_tensor(samples['returns'], device=self.device)
        old_dist = merge_distributions(samples['aux_batch']['old_dist'])
        info = self.callback.on_update_start(self.iterations, method="update_auxiliary",
                                             model=self.model, obs=obs_batch, returns=ret_batch, old_dist=old_dist)

        model_output = self.model(obs_batch)
        a_dist, v = model_output.distributions, model_output.values
        aux_v = self.model.aux_critic(obs_batch).values
        aux_loss = self.mse_loss(v.detach(), aux_v)
        kl_loss = a_dist.kl_divergence(old_dist).mean()
        value_loss = self.mse_loss(v, ret_batch)
        loss = aux_loss + self.kl_beta * kl_loss + value_loss
        self.optimizer.zero_grad()
        loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        if self.distributed_training:
            info.update({f"aux-loss/rank_{self.rank}": aux_loss.item(),
                         f"kl-loss/rank_{self.rank}": kl_loss.item(),
                         f"value-loss/rank_{self.rank}": value_loss.item(),
                         f"loss/rank_{self.rank}": loss.item()})
        else:
            info.update({"aux-loss": aux_loss.item(),
                         "kl-loss": kl_loss.item(),
                         "value-loss": value_loss.item(),
                         "loss": loss.item()})
        info.update(self.callback.on_update_end(self.iterations, method="update_auxiliary",
                                                model=self.model, info=info,
                                                a_dist=a_dist, v_pred=v, v_aux=aux_v,
                                                aux_loss=aux_loss, kl_loss=kl_loss, value_loss=value_loss, loss=loss))
        return info

    def update(self, *args):
        return
