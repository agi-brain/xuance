from typing import Dict, Optional
from xuance.common import AgentGrouping

import mindspore.nn.probability.distribution as msd
from xuance.mindspore import ms, ops, nn, Tensor, Module, ModuleDict
from xuance.mindspore.utils import AgentGroupedTensor
from xuance.mindspore.rl_models.modules import MultiAgentModelOutput, RNN_State
from xuance.mindspore.rl_models.architectures.multi_agent.value_factorization import MixingQNetwork
from xuance.mindspore.rl_models.architectures.multi_agent.actor_critic import IndependentActorCritic


class MeanFieldQNetwork(MixingQNetwork):
    def __init__(self,
                 grouping: AgentGrouping,
                 q_networks: ModuleDict,
                 mixer: Module,
                 use_rnn: bool = False,
                 use_distributed_training: bool = False,
                 **kwargs):
        super(MeanFieldQNetwork, self).__init__(
            grouping=grouping,
            q_networks=q_networks,
            mixer=mixer,
            use_rnn=use_rnn,
            use_distributed_training=use_distributed_training,
            **kwargs
        )
        # The choice of policy: Boltzmann policy or greedy policy. (Default is 'greedy')
        self.n_actions_max = kwargs['n_actions_max']
        self.policy_type = kwargs['policy_type']
        self.softmax = nn.Softmax(axis=-1)
        self.temperature = kwargs['temperature']

    def construct(
            self,
            observations: AgentGroupedTensor,
            agent_indices: AgentGroupedTensor,
            mean_actions: AgentGroupedTensor | None = None,
            avail_actions: AgentGroupedTensor | None = None,
            group_key: Optional[str] = None,
            rnn_states: Dict[str, RNN_State | dict] = None
    ) -> MultiAgentModelOutput:
        rep_out, rnn_states_new, actions, evalQ = {}, {}, {}, {}
        input_shape = observations.grouped_tensor[self.group_keys[0]].shape
        batch_size = input_shape[0]
        seq_len = input_shape[2] if self.use_rnn else 1

        group_list = self.group_keys if group_key is None else [group_key]

        for group in group_list:
            n_agent = self.n_group_agents[group]
            batch_shape = (batch_size, n_agent, seq_len) if self.use_rnn else (batch_size, n_agent)

            input_kwargs = {
                "agent_indices": agent_indices.packed(group)
            }
            if self.use_rnn:
                input_kwargs["rnn_states"] = rnn_states[group]

            q_values, rnn_states_new[group] = self.individual_q_networks[group](observations.packed(group),
                                                                                mean_actions.packed(group),
                                                                                **input_kwargs)

            # Q value shape: batch_size * n_agent * -1 or batch_size * n_agent * seq_len * -1
            evalQ[group] = q_values.reshape(*batch_shape, -1)

            evalQ_detach = ops.stop_gradient(evalQ[group].copy())
            if avail_actions is not None:
                evalQ_detach[avail_actions.group(group) == 0] = -1e10

            if self.policy_type == "Boltzmann":
                actions_prob = self.get_boltzmann_policy(evalQ_detach)
                actions[group] = msd.Categorical(probs=actions_prob, dtype=ms.int32).sample()

            elif self.policy_type == "greedy":
                actions[group] = evalQ_detach.argmax(dim=-1, keepdim=False)
            else:
                raise NotImplementedError

        return MultiAgentModelOutput(
            actions=AgentGroupedTensor(actions, self.grouping),
            values=AgentGroupedTensor(evalQ, self.grouping),
            rnn_states=rnn_states_new
        )

    def Qtarget(
            self,
            observations: AgentGroupedTensor,
            agent_indices: AgentGroupedTensor,
            mean_actions: AgentGroupedTensor | None = None,
            avail_actions: AgentGroupedTensor | None = None,
            group_key: Optional[str] = None,
            rnn_states: Dict[str, RNN_State | dict] = None
    ) -> MultiAgentModelOutput:
        rep_out, rnn_states_new, actions, targetQ = {}, {}, {}, {}
        input_shape = observations.grouped_tensor[self.group_keys[0]].shape
        batch_size = input_shape[0]
        seq_len = input_shape[2] if self.use_rnn else 1

        group_list = self.group_keys if group_key is None else [group_key]

        for group in group_list:
            n_agent = self.n_group_agents[group]
            batch_shape = (batch_size, n_agent, seq_len) if self.use_rnn else (batch_size, n_agent)

            target_input_kwargs = {
                "agent_indices": agent_indices.packed(group)
            }
            if self.use_rnn:
                target_input_kwargs["rnn_states"] = rnn_states[group]

            q_values, rnn_states_new[group] = self.target_individual_q_networks[group](observations.packed(group),
                                                                                       mean_actions.packed(group),
                                                                                       **target_input_kwargs)

            targetQ[group] = q_values.reshape(*batch_shape, -1)

            targetQ_detach = ops.stop_gradient(targetQ[group].copy())
            if avail_actions is not None:
                targetQ_detach[avail_actions.group(group) == 0] = -1e10

            if self.policy_type == "Boltzmann":
                actions_prob = self.get_boltzmann_policy(targetQ_detach)
                actions[group] = msd.Categorical(probs=actions_prob, dtype=ms.int32).sample()
            elif self.policy_type == "greedy":
                actions[group] = targetQ_detach.argmax(dim=-1, keepdim=False)
            else:
                raise NotImplementedError

        return MultiAgentModelOutput(
            actions=AgentGroupedTensor(actions, self.grouping),
            values=AgentGroupedTensor(targetQ, self.grouping),
            rnn_states=rnn_states_new,
        )

    def get_boltzmann_policy(self, q):
        actions_prob = self.softmax(q / self.temperature)
        return actions_prob

    def get_mean_actions(self,
                         actions: Dict[str, Tensor],  # Dict of agent-wise tensor
                         agent_mask_tensor: Tensor, batch_size: int) -> Dict[str, Tensor]:
        masked_mean_actions_dict = {}
        actions_tensor = ops.stack([v for v in actions.values()], axis=-1).reshape([-1, self.n_agents])
        actions_onehot = ops.one_hot(actions_tensor, self.n_actions_max)

        # count alive neighbors
        _eyes = ops.repeat_elements(ops.eye(self.n_agents).unsqueeze(0), batch_size, axis=0)
        agent_mask_diagonal = ops.repeat_elements(agent_mask_tensor.unsqueeze(-1), self.n_agents, axis=2) * _eyes
        agent_mask_neighbors = ops.repeat_elements(agent_mask_tensor.unsqueeze(-1), self.n_agents,
                                                   axis=2) - agent_mask_diagonal
        agent_alive_neighbors = agent_mask_neighbors.sum(dim=-1, keepdim=True)

        # calculate mean actions of each agent's neighbors
        agent_mask_repeat = ops.repeat_elements(agent_mask_tensor.unsqueeze(-1), self.n_actions_max, axis=2)
        actions_onehot = actions_onehot * agent_mask_repeat
        actions_sum = ops.repeat_elements(actions_onehot.sum(dim=-2, keepdim=True), self.n_agents, axis=1)
        actions_neighbors_sum = actions_sum - actions_onehot  # Sum of other agents' actions.
        actions_mean_masked = actions_neighbors_sum * agent_mask_repeat / agent_alive_neighbors
        for i, agent_key in enumerate(self.agent_keys):
            masked_mean_actions_dict[agent_key] = actions_mean_masked[:, i]
        return masked_mean_actions_dict

    def copy_target(self):
        for ep, tp in zip(self.individual_q_networks.trainable_params(),
                          self.target_individual_q_networks.trainable_params()):
            tp.assign_value(ep)


class MeanFiledActorCritic(IndependentActorCritic):
    def __init__(self,
                 grouping: AgentGrouping,
                 actors: ModuleDict,
                 critics: Module | ModuleDict,
                 use_rnn: bool = False,
                 use_distributed_training: bool = False,
                 **kwargs):
        super(MeanFiledActorCritic, self).__init__(
            grouping=grouping,
            actors=actors,
            critics=critics,
            use_rnn=use_rnn,
            use_distributed_training=use_distributed_training,
            **kwargs
        )
        self.n_actions_max = kwargs['n_actions_max']
        self.softmax = nn.Softmax(axis=-1)
        self.temperature = kwargs['temperature']

    def get_boltzmann_policy(self, logits: Tensor) -> Tensor:
        """Convert Q-values to a Boltzmann (softmax) policy distribution.

        Args:
            logits (Tensor): Q-value tensor of shape [..., n_actions].

        Returns:
            Tensor: Probability distribution over actions with same shape as `q`.
        """
        actions_prob = self.softmax(logits / self.temperature)
        return actions_prob

    def construct(
            self,
            observations: AgentGroupedTensor,
            agent_indices: AgentGroupedTensor,
            avail_actions: AgentGroupedTensor | None = None,
            group_key: Optional[str] = None,
            rnn_states: Dict[str, RNN_State | dict] = None,
            deterministic: bool = False
    ) -> MultiAgentModelOutput:
        rnn_states_new, pi_dists, actions = {}, {}, {}
        input_shape = observations.grouped_tensor[self.group_keys[0]].shape
        batch_size = input_shape[0]
        seq_len = input_shape[2] if self.use_rnn else 1

        group_list = self.group_keys if group_key is None else [group_key]

        for group in group_list:
            n_agent = self.n_group_agents[group]
            batch_shape = (batch_size, n_agent, seq_len) if self.use_rnn else (batch_size, n_agent)

            actor_kwargs = {
                "agent_indices": agent_indices.packed(group)
            }
            if avail_actions is not None:
                actor_kwargs["avail_actions"] = avail_actions.packed(group)
            if self.use_rnn:
                actor_kwargs["rnn_states"] = rnn_states[group]

            pi_logits, rnn_states_new[group] = self.actors[group](observations.packed(group), **actor_kwargs)
            pi_probs = self.get_boltzmann_policy(pi_logits)
            self.actors[group].actor_head.policy_distribution.set_param(probs=pi_probs)
            policy_dist = self.actors[group].actor_head.policy_distribution

            if deterministic:
                sampled_actions = policy_dist.deterministic_sample()
            else:
                sampled_actions = policy_dist.stochastic_sample()

            actions[group] = sampled_actions.reshape(*batch_shape)

            pi_dists[group] = policy_dist

        return MultiAgentModelOutput(
            actions=AgentGroupedTensor(actions, self.grouping),
            distributions=pi_dists,
            actor_rnn_states=rnn_states_new
        )

    def get_mean_actions(self,
                         actions: Dict[str, Tensor],
                         agent_mask_tensor: Tensor, batch_size: int) -> Dict[str, Tensor]:
        masked_mean_actions_dict = {}
        actions_tensor = ops.stack([v for v in actions.values()], axis=-1).reshape([-1, self.n_agents])
        actions_onehot = ops.one_hot(actions_tensor, self.n_actions_max)

        # count alive neighbors
        _eyes = ops.repeat_elements(ops.eye(self.n_agents).unsqueeze(0), batch_size, axis=0)
        agent_mask_diagonal = ops.repeat_elements(agent_mask_tensor.unsqueeze(-1), self.n_agents, axis=2) * _eyes
        agent_mask_neighbors = ops.repeat_elements(agent_mask_tensor.unsqueeze(-1), self.n_agents,
                                                   axis=2) - agent_mask_diagonal
        agent_alive_neighbors = agent_mask_neighbors.sum(dim=-1, keepdim=True)

        # calculate mean actions of each agent's neighbors
        agent_mask_repeat = ops.repeat_elements(agent_mask_tensor.unsqueeze(-1), self.n_actions_max, axis=2)
        actions_onehot = actions_onehot * agent_mask_repeat
        actions_sum = ops.repeat_elements(actions_onehot.sum(dim=-2, keepdim=True), self.n_agents, axis=1)
        actions_neighbors_sum = actions_sum - actions_onehot  # Sum of other agents' actions.
        actions_mean_masked = actions_neighbors_sum * agent_mask_repeat / agent_alive_neighbors
        for i, agent_key in enumerate(self.agent_keys):
            masked_mean_actions_dict[agent_key] = actions_mean_masked[:, i]
        return masked_mean_actions_dict

    def get_values(
            self,
            observations: AgentGroupedTensor,
            agent_indices: AgentGroupedTensor,
            mean_actions: AgentGroupedTensor | None = None,
            group_key: Optional[str] = None,
            rnn_states: Dict[str, RNN_State | dict] = None,
            **kwargs
    ) -> MultiAgentModelOutput:
        rnn_states_new, values = {}, {}
        input_shape = observations.grouped_tensor[self.group_keys[0]].shape
        batch_size = input_shape[0]
        seq_len = input_shape[2] if self.use_rnn else 1

        group_list = self.group_keys if group_key is None else [group_key]

        for group in group_list:
            n_agent = self.n_group_agents[group]
            batch_shape = (batch_size, n_agent, seq_len) if self.use_rnn else (batch_size, n_agent)

            critic_kwargs = {
                "agent_indices": agent_indices.packed(group)
            }
            if self.use_rnn:
                critic_kwargs["rnn_states"] = rnn_states[group]

            critic_value, rnn_states_new[group] = self.critics[group](observations.packed(group),
                                                                      mean_actions.packed(group),
                                                                      **critic_kwargs)

            values[group] = critic_value.reshape(*batch_shape, 1)

        return MultiAgentModelOutput(
            values=AgentGroupedTensor(values, self.grouping),
            critic_rnn_states=rnn_states_new
        )
