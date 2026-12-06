# Rainbow DQN

**Paper Link:** [**https://ojs.aaai.org/index.php/AAAI/article/view/11796**](https://ojs.aaai.org/index.php/AAAI/article/view/11796)

Rainbow DQN (Hessel et al., AAAI 2018) is an off-policy, model-free value-based algorithm that
unifies six complementary extensions of [**DQN**](./dqn.md) into a single agent:

1. **Double Q-learning**: selects the greedy next action with the online network and evaluates it
   with the target network to mitigate overestimation bias.
2. **Prioritized Experience Replay (PER)**: samples transitions proportionally to their KL
   distributional loss and corrects bias with annealed importance-sampling weights.
3. **Dueling Networks**: decomposes return logits into state-value and zero-centered action-advantage
   streams across every atom.
4. **Multi-step Learning ($n$-step returns)**: bootstraps after $n$ discounted rewards to propagate
   reward signal faster across horizons.
5. **Distributional RL (C51)**: models the full return distribution over $N$ fixed support atoms in
   $[v_{\min}, v_{\max}]$.
6. **Noisy Nets**: replaces $\epsilon$-greedy exploration with learnable factorised Gaussian parameter
   noise (`NoisyLinear`) in the value and advantage streams.

This table lists some general features about the Rainbow DQN algorithm in XuanCe (PyTorch backend):

| Features of Rainbow DQN | Values | Description                                              |
|-------------------------|--------|----------------------------------------------------------|
| On-policy               | ❌      | The behavior policy is the same as the target policy.    |
| Off-policy              | ✅      | The behavior policy is different from the target policy. |
| Model-free              | ✅      | No need to prepare an environment dynamics model.        |
| Model-based             | ❌      | Need an environment model to train the policy.           |
| Discrete Action         | ✅      | Deal with discrete action space.                         |
| Continuous Action       | ❌      | Deal with continuous action space.                       |

## Method

### Dueling Distributional Noisy Head

Given representation features $\phi(s)$, the dueling value stream $V_\theta(s) \in \mathbb{R}^{N}$
and advantage stream $A_\theta(s, a) \in \mathbb{R}^{|\mathcal{A}| \times N}$ are parameterized with
factorised Gaussian `NoisyLinear` layers. For atom $z_i = v_{\min} + i \Delta z$, action
probabilities are computed via:

$$
p_i(s, a) = \operatorname{softmax}_i\!\left(
    V_\theta(s)_i + A_\theta(s, a)_i - \frac{1}{|\mathcal{A}|} \sum_{a'} A_\theta(s, a')_i
\right)
$$

and expected action values are $Q(s, a) = \sum_{i=0}^{N-1} z_i \, p_i(s, a)$.

### Multi-step Double Distributional Target & PER

For an $n$-step transition $(s_t, a_t, R_t^{(n)}, s_{t+n}, d_{t+n})$ with truncated return
$R_t^{(n)} = \sum_{k=0}^{m-1} \gamma^k r_{t+k}$, the greedy next action is chosen by the online
network $a^* = \arg\max_a Q_{\theta}(s_{t+n}, a)$, and the target network's distribution
$p_{\bar{\theta}}(s_{t+n}, a^*)$ is projected onto the fixed atoms $\{z_i\}$ via C51 categorical
projection $\Phi$ under discount $(1 - d_{t+n}) \gamma^m$. Transitions are sampled with priority
$p_t \propto D_{\text{KL}}(\Phi \hat{Z}_{t+n} \,\|\, Z_\theta(s_t, a_t))^\alpha$ and weighted by
importance-sampling coefficients $w_t \propto (N \cdot P(t))^{-\beta}$.

## Run Rainbow DQN in XuanCe

Before running Rainbow DQN in XuanCe, make sure `xuance` is installed with PyTorch following
the [**installation steps**](./../../usage/installation.rst#install-xuance).

### Run Built-in Demos

```python3
import xuance

runner = xuance.get_runner(
    algo='rainbow',
    env='classic_control',  # Choices: classic_control, box2d, atari.
    env_id='CartPole-v1',   # Choices: CartPole-v1, LunarLander-v3, ALE/Breakout-v5, etc.
)
runner.run(mode='train')  # Or mode='benchmark'
```

### Run With Self-defined Configs

```python3
import xuance

runner = xuance.get_runner(
    algo='rainbow',
    env='classic_control',
    env_id='CartPole-v1',
    config_path='my_rainbow_config.yaml',
)
runner.run(mode='train')
```

## Citation

```{code-block} bibtex
@inproceedings{hessel2018rainbow,
  title={Rainbow: Combining Improvements in Deep Reinforcement Learning},
  author={Hessel, Matteo and Modayil, Joseph and Van Hasselt, Hado and Schaul, Tom and Ostrovski, Georg and Dabney, Will and Horgan, Dan and Piot, Bilal and Azar, Mohammad and Silver, David},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={32},
  number={1},
  year={2018}
}
```
