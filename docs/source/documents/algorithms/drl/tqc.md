# Truncated Quantile Critics (TQC)

**Paper Link:** [**https://proceedings.mlr.press/v119/kuznetsov20a/kuznetsov20a.pdf**](https://proceedings.mlr.press/v119/kuznetsov20a/kuznetsov20a.pdf)

Truncated Quantile Critics (TQC) is an off-policy, model-free maximum-entropy actor-critic algorithm
introduced by Kuznetsov et al. (ICML 2020) for continuous control. TQC combines distributional
quantile critic ensembles with quantile truncation in the Bellman backup to provide fine-grained
control over overestimation bias while preserving soft actor-critic entropy regularization.

This table lists some general features about the TQC algorithm in XuanCe (PyTorch backend):

| Features of TQC   | Values | Description                                              |
|-------------------|--------|----------------------------------------------------------|
| On-policy         | ❌      | The behavior policy is the same as the target policy.    |
| Off-policy        | ✅      | The behavior policy is different from the target policy. |
| Model-free        | ✅      | No need to prepare an environment dynamics model.        |
| Model-based       | ❌      | Need an environment model to train the policy.           |
| Discrete Action   | ❌      | Only continuous action spaces are supported.             |
| Continuous Action | ✅      | Supports continuous action spaces (`SAC_GaussianActor`). |

## Distributional Quantile Critics and Truncation

Instead of maintaining two scalar critics as in SAC, TQC maintains an ensemble of $N$ distributional
quantile critics $\{Z_{\psi_1}, \dots, Z_{\psi_N}\}$ (`n_critics`), each predicting $M$ quantile
atoms (`n_quantiles`) at cumulative probabilities $\tau_m = \frac{2m + 1}{2M}$:

1. **Mixture Target & Truncation:** Given next actions $a' \sim \pi_\phi(\cdot \mid s')$, the target
   critics produce $N \cdot M$ quantile atoms $\{z_{(1)}(s', a') \le \dots \le z_{(NM)}(s', a')\}$.
   Sorting and dropping the largest $d = N \cdot \text{top\_quantiles\_to\_drop\_per\_net}$ atoms
   yields the $k = NM - d$ truncated targets:

$$
y_j(s, a) = r + \gamma (1 - \text{terminal}) \left( z_{(j)}(s', a') - \alpha \log \pi_\phi(a' \mid s') \right),
\quad j = 1, \dots, k
$$

2. **Quantile Huber Critic Loss:** Each critic $Z_{\psi_n}$ minimizes the asymmetric quantile Huber
   loss between its $M$ quantile atoms and all $k$ truncated target atoms:

$$
\mathcal{L}_{\text{critic}} = \frac{1}{B N M k} \sum_{b,n,m,j}
\left|\tau_m - \mathbb{I}(\delta_{b,n,m,j} < 0)\right| \frac{\mathcal{L}_\kappa(\delta_{b,n,m,j})}{\kappa},
\quad \delta_{b,n,m,j} = y_{b,j} - \theta_{n,m}(s_b, a_b)
$$

3. **Actor & Entropy Update:** The policy maximizes the expected average value over all $N \cdot M$
   quantile atoms plus entropy, with optional automatic temperature tuning on $\alpha$:

$$
\mathcal{L}_{\text{actor}}(\phi) = \mathbb{E}_{s \sim \mathcal{D},\, a \sim \pi_\phi(\cdot \mid s)}
\left[ \alpha \log \pi_\phi(a \mid s) - \frac{1}{NM} \sum_{n=1}^{N} \sum_{m=1}^{M} \theta_{n,m}(s, a) \right]
$$

## Run TQC in XuanCe

Before running TQC in XuanCe, make sure `xuance` is installed with PyTorch following
the [**installation steps**](./../../usage/installation.rst#install-xuance).

### Run Built-in Demos

```python3
import xuance

runner = xuance.get_runner(
    algo='tqc',
    env='classic_control',  # Choices: classic_control, box2d, mujoco, citylearn.
    env_id='Pendulum-v1',   # Choices: Pendulum-v1, BipedalWalker-v3, Ant-v4, etc.
)
runner.run(mode='train')  # Or mode='benchmark'
```

### Run With Self-defined Configs

```python3
import xuance

runner = xuance.get_runner(
    algo='tqc',
    env='mujoco',
    env_id='Ant-v4',
    config_path='my_tqc_config.yaml',
)
runner.run(mode='train')
```

## Citation

```{code-block} bibtex
@inproceedings{kuznetsov2020controlling,
  title={Controlling Overestimation Bias with Truncated Mixture of Continuous Distributional Quantile Critics},
  author={Kuznetsov, Arsenii and Shvechikov, Pavel and Grishin, Alexander and Vetrov, Dmitry},
  booktitle={Proceedings of the 37th International Conference on Machine Learning (ICML)},
  pages={5556--5566},
  year={2020}
}
```
