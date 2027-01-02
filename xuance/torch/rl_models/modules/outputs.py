from dataclasses import dataclass, field
from typing import Any, Optional, Dict

import torch

from xuance.torch import Tensor
from xuance.torch.utils import AgentGroupedTensor
from .distributions import Distribution


@dataclass
class RNN_State:
    hidden_states: Optional[Tensor] | None = None
    cell_states: Optional[Tensor] | None = None

    @torch.no_grad()
    def reset(self, dones):
        if self.hidden_states is None:
            return self

        mask = torch.as_tensor(dones, dtype=torch.bool, device=self.hidden_states.device).reshape(1, -1, 1)
        self.hidden_states.masked_fill_(mask, 0.0)

        if self.cell_states is not None:
            self.cell_states.masked_fill_(mask, 0.0)

        return self


@dataclass
class RepresentationOutput:
    embeddings: Tensor
    rnn_states: RNN_State | None = None
    aux: dict[str, Any] = field(default_factory=dict)


@dataclass
class StochasticActorOutput:
    representations: RepresentationOutput
    distributions: Optional[Distribution] = None


@dataclass
class DeterministicActorOutput:
    representations: RepresentationOutput
    actions: Optional[Tensor] | None = None


@dataclass
class CriticOutput:
    representations: RepresentationOutput | dict
    values: Dict[str, Tensor] | Tensor


@dataclass
class TwinCriticOutput:
    representations_1: RepresentationOutput
    representations_2: RepresentationOutput
    values_1: Tensor
    values_2: Tensor


@dataclass
class ModelOutput:
    actions: Optional[Tensor] | None = None
    distributions: Optional[Distribution] = None
    values: Optional[Tensor] | None = None
    rep_out: RepresentationOutput | None = None
    actor_rep_out: RepresentationOutput | None = None
    critic_rep_out: RepresentationOutput | None = None


@dataclass
class MultiAgentModelOutput:
    actions: AgentGroupedTensor | None = None
    log_probs: AgentGroupedTensor | None = None
    distributions: Dict[str, Distribution] | None = None
    values: AgentGroupedTensor | None = None
    rnn_states: Dict[str, RNN_State] | None = None
    actor_rnn_states: Dict[str, RNN_State] | None = None
    critic_rnn_states: Dict[str, RNN_State] | None = None
    rep_out: Dict[str, RepresentationOutput] | None = None
    actor_rep_out: Dict[str, RepresentationOutput] | None = None
    critic_rep_out: Dict[str, RepresentationOutput] | None = None


@dataclass(slots=True)
class ActionOutput:
    actions: Tensor

    distributions: Optional[Distribution] | None = None
    log_probs: Optional[Tensor] = None
    values: Optional[Tensor] = None

    rnn_states: Optional[RNN_State] = None

    # Auxiliary output for special algorithms
    auxiliary: Any = field(default_factory=dict)


@dataclass(slots=True)
class MARLActionOutput:
    env_actions: list

    # Original actions that output by the model
    policy_actions: Optional[AgentGroupedTensor] = None

    rnn_states: Optional[Dict[str, RNN_State]] = None
    rnn_states_actor: Optional[Dict[str, RNN_State]] = None
    rnn_states_critic: Dict[str, RNN_State] | Dict[str, Dict[str, RNN_State]] = None

    log_probs: dict = None
    values: dict = None

    # Auxiliary output for special algorithms
    auxiliary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DRL_Batch:
    batch_size: int
    observations: Tensor
    actions: Tensor
    next_observations: Optional[Tensor] | None = None
    rewards: Optional[Tensor] | None = None
    terminals: Optional[Tensor] | None = None
    values: Optional[Tensor] | None = None
    returns: Optional[Tensor] | None = None
    advantages: Optional[Tensor] | None = None
    avail_actions: Optional[Tensor] | None = None
    old_log_probs: Optional[Tensor] | None = None
    old_distributions: Optional[Any] = None


@dataclass
class MARLBatch:
    batch_size: int
    seq_length: int
    agent_indices: AgentGroupedTensor
    observations: AgentGroupedTensor
    actions: AgentGroupedTensor
    global_states: AgentGroupedTensor | None = None
    avail_actions: AgentGroupedTensor | None = None
    agent_masks: AgentGroupedTensor | None = None
    filled_masks: Tensor | None = None  # Shape: batch_size * seq_length

    def valid_mask(
            self,
            group: str,  # The selected group key
            n_agents: int  # Number of agents in the group
    ) -> Tensor:
        mask = self.agent_masks.grouped_tensor[group]

        if self.filled_masks is not None:
            mask = mask * self.filled_masks.unsqueeze(1).repeat(1, n_agents, 1)

        return mask

    def flatten_valid(self, x, group):
        return x.reshape(-1), self.valid_mask(group).reshape(-1)


@dataclass
class OnPolicyMARLBatch(MARLBatch):
    returns: AgentGroupedTensor | None = None
    values: AgentGroupedTensor | None = None
    advantages: AgentGroupedTensor | None = None
    old_log_probs: AgentGroupedTensor | None = None


@dataclass
class OffPolicyMARLBatch(MARLBatch):
    next_observations: AgentGroupedTensor | None = None
    next_global_states: Tensor | None = None
    next_avail_actions: AgentGroupedTensor | None = None
    rewards: AgentGroupedTensor | None = None
    terminals: AgentGroupedTensor | None = None

