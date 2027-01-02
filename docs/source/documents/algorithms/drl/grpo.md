# Group Relative Policy Optimization (GRPO)

[**DeepSeekMath**](https://arxiv.org/abs/2402.03300) introduced Group Relative Policy Optimization
(GRPO) for comparing responses to the same prompt. XuanCe adapts this idea to single-agent control.
The PyTorch agent compares trajectories collected in parallel environments. Their initial states
can differ, so the group baseline reflects both the policy and the mix of starting states.

| Features of GRPO | Values | Description |
|------------------|--------|-------------|
| On-policy | ✅ | Each rollout stores the log probability of every sampled action. |
| Model-free | ✅ | Training uses rewards from the environment. |
| Critic-free | ✅ | A group of returns supplies the baseline. Only the actor is optimized. |
| Discrete Action | ✅ | `CategoricalActor` samples from a categorical distribution. |
| Continuous Action | ✅ | `GaussianActor` samples from a diagonal Gaussian distribution. |

## Group-relative advantages

Each termination or time-limit truncation ends a segment. The agent orders segments by environment
index and then by time, and splits them into groups of up to `group_size` segments. It keeps the
last group even when it is smaller than the others.

With `return_mode="episode"`, the agent assigns each step in a segment the same discounted
episode return. If the prefix collected in earlier rollouts has return $P$ and length $m$, the
return for a segment of length $L$ is

$$
R = P + \sum_{k=0}^{L-1} \gamma^{m+k} r_k.
$$

Each segment contributes one return to its group's mean $\mu_g$ and population standard
deviation $\sigma_g$. The advantage is

$$
A_i = \frac{R_i-\mu_g}{\sigma_g+\varepsilon}.
$$

For example, with $\gamma=1$ and episode returns of 10 and 30, the group mean is 20 and the
standard deviation is 10. The two episodes receive advantages close to $-1$ and $+1$.
Setting `std_normalize=False` keeps the centered values $-10$ and $+10$, following the
normalization choice in [Dr. GRPO](https://arxiv.org/abs/2503.20783).

With `return_mode="rtg"`, each transition receives its own reward-to-go
$G_t=r_t+\gamma G_{t+1}$. The recursion starts from zero at each segment boundary.
The agent pools all $G_t$ in a group to compute the mean and standard deviation, so longer
segments contribute more observations. Prefix rewards never enter a step's reward-to-go.

- With `std_normalize=True`, a single-segment group or a group with a standard deviation
  below `zero_std_tol` receives zero advantages. Other groups use `adv_eps` in the denominator.
- With `std_normalize=False`, the agent always subtracts the group mean and ignores
  `zero_std_tol`. A lone episode return gives zero advantage. In reward-to-go mode a lone
  segment with step returns of 6 and 8 gives advantages of $-1$ and $+1$.
  Both settings apply the optional symmetric `adv_clip` after centering or standardizing.
- Incomplete rollout tails form separate groups. Set `mask_incomplete_episodes=True` to give
  tails zero advantage whenever the rollout contains a completed episode. If none finishes,
  the agent still compares the tails. Equal returns give zero relative signal.
- The next rollout inherits the discounted return and elapsed length of each unfinished episode.
  Previous updates are never recomputed. A training checkpoint saves these counters along
  with the local episode step counts and undiscounted scores used when workers omit them.
  With the same worker count and horizon it also restores any partially collected rollout.
  Resuming the same episode requires a matching environment state, which the agent does
  not save. A model file restores the learner and uses the accompanying observation
  statistics file for normalization. Use a training checkpoint to resume the step counters.

## Clipped policy objective

For the behavior policy $\pi_{\mathrm{old}}$, define
$\rho_t=\pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$.
The learner minimizes the following loss over sampled transitions.

$$
\mathcal L = -\mathbb E_t\left[
  \min\left(\rho_t A_t,
  \operatorname{clip}(\rho_t,1-\epsilon_l,1+\epsilon_h) A_t\right)
\right] - c_H\mathbb E_t[H(\pi_\theta)] + \beta\mathbb E_t[k_3].
$$

`clip_range` sets both margins. Set `clip_range_high` independently for
[DAPO-style asymmetric clipping](https://arxiv.org/abs/2503.14476).
`ent_coef` sets $c_H$. A positive `kl_beta` creates a frozen reference actor for the penalty
$k_3=\exp(\Delta)-\Delta-1$, with
$\Delta=\log\pi_{\mathrm{ref}}(a_t\mid s_t)-\log\pi_\theta(a_t\mid s_t)$.
The reference stays fixed unless `ref_update_interval` specifies a positive number of
optimizer steps between copies. Set `kl_beta=0` to omit the reference actor.
The learner bounds $\Delta$ to $[-20,20]$ (or $[-10,10]$ for float16 inputs) and
computes the penalty in at least float32. Only the current actor receives gradients.

The separate `approx_kl` metric compares the current policy to the stored behavior policy.
If it exceeds `target_kl`, the learner finishes that minibatch and skips the rest of the
rollout's updates. `early_stop_epoch` records the one-based epoch.

## Run GRPO in XuanCe

Follow the [installation steps](./../../usage/installation.rst#install-xuance) for PyTorch.

`group_size`, `horizon_size`, `n_epochs`, `n_minibatch` and the evaluation episode count
must be positive integers. Minibatches contain at least one transition. The actor supports
discrete actions and vector Box actions. For vector environments that supply Gymnasium
`Dict` observations, GRPO flattens the features in space order before normalization.
An omitted `activation_action` gives a linear Gaussian mean. An omitted or null
`initial_log_std` keeps the actor's default log standard deviation of $-1$.

### Run Built-in Demos

```python3
from xuance import get_runner

runner = get_runner(algo="grpo", env="classic_control", env_id="CartPole-v1")
runner.run(mode="train")
```

CartPole uses episode returns. Pendulum uses reward-to-go for its fixed-length episodes.
The Pendulum preset uses a linear Gaussian mean (`activation_action: null`) to reach the full
torque range, starts with unit standard deviation (`initial_log_std: 0.0`), and refreshes the
reference every 24 minibatches. The environment clips sampled torques to its bounds.
The other presets cover `Acrobot-v1`, `box2d/LunarLander-v3`, and MuJoCo tasks such as `Ant-v4`.

### Run With Self-defined Configs

Override individual settings with `parser_args` or supply a full YAML file through `config_path`.

```python3
from argparse import Namespace
from xuance import get_runner

runner = get_runner(
    algo="grpo", env="classic_control", env_id="Pendulum-v1",
    parser_args=Namespace(device="cpu", clip_range_high=0.28, target_kl=0.02),
)
runner.run(mode="benchmark")
```

## Citation

```{code-block} bibtex
@article{shao2024deepseekmath,
  title={DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models},
  author={Shao, Zhihong and Wang, Peiyi and Zhu, Qihao and Xu, Runxin and Song, Junxiao
          and Bi, Xiao and Zhang, Haowei and Zhang, Mingchuan and Li, Y. K. and Wu, Y. and Guo, Daya},
  journal={arXiv preprint arXiv:2402.03300},
  year={2024}
}
```
