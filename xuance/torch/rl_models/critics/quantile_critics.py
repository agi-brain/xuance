import numpy as np
import torch
from copy import deepcopy
from typing import Callable, Optional, Sequence, Type, Union
from gymnasium.spaces import Box
from torch import Tensor
from torch.nn import Module, ModuleList
from xuance.torch.rl_models.heads import QuantileValueHead
from xuance.torch.rl_models.modules import CriticOutput


class QuantileEnsembleActionValueCritic(Module):
    """Ensemble of distributional quantile critics Z_1..Z_N(s, a) for TQC."""

    def __init__(self,
                 representation: Module,
                 action_space: Box,
                 critic_hidden_size: Sequence[int],
                 n_critics: int = 5,
                 n_quantiles: int = 25,
                 normalizer: Optional[Type[Module]] = None,
                 initializer: Optional[Callable[..., Tensor]] = None,
                 activation: Optional[Type[Module]] = None,
                 device: Optional[Union[str, int, torch.device]] = None,
                 **kwargs) -> None:
        super().__init__()
        if not isinstance(action_space, Box):
            raise ValueError("action_space must be Box.")
        if n_critics <= 0:
            raise ValueError(f"n_critics must be positive, got {n_critics}.")
        if n_quantiles <= 0:
            raise ValueError(f"n_quantiles must be positive, got {n_quantiles}.")

        self.action_space = action_space
        self.action_dim = int(np.prod(action_space.shape))
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles

        self.representation_info_shape = representation.output_shapes
        self.feature_dim = self.representation_info_shape["state"][0] + self.action_dim

        self.representations = ModuleList(
            [representation if i == 0 else deepcopy(representation) for i in range(n_critics)]
        )
        self.critic_heads = ModuleList(
            [
                QuantileValueHead(
                    feature_dim=self.feature_dim,
                    hidden_size=critic_hidden_size,
                    n_quantiles=n_quantiles,
                    normalizer=normalizer,
                    initializer=initializer,
                    activation=activation,
                    device=device,
                    **kwargs,
                )
                for _ in range(n_critics)
            ]
        )

    def forward(self,
                observation: Union[Tensor, dict],
                actions: Tensor,
                **kwargs) -> CriticOutput:
        rep_outs = {}
        quantile_list = []
        for idx, (rep, head) in enumerate(zip(self.representations, self.critic_heads)):
            rep_out = rep(observation, **kwargs)
            rep_outs[f"critic_{idx}"] = rep_out
            critic_in = torch.concat([rep_out.embeddings, actions], dim=-1)
            quantile_list.append(head(critic_in, **kwargs))
        quantiles = torch.stack(quantile_list, dim=1)
        return CriticOutput(representations=rep_outs, values=quantiles)
