# Off-policy Actor Critic

## Introduction

- Policy gradient is on-policy, because the gradient $\nabla_\theta J(\theta) = \mathbb{E}_{S\sim\mu, {\color{red}A\sim\pi}}[*]$
- We can convert it to off-policy by using importance sampling.

## Illustrative Example

Consider a random variable $X\in\mathcal{X}=\{+1,-1\}$. If the probability distribution of $X$ is $p_0$:

$$
p_0(X=+1)=0.5 \quad p_0(X=-1)=0.5
$$

then the expectation of $X$ is

$$
\mathbb{E}_{X\sim p_0}[X] = (+1)\cdot 0.5 + (-1)\cdot 0.5 = 0
$$

Question: how to estimate $\mathbb{E}[X]$ by using some samples $\{x_i\}$?

### Case 1 (familiar)

The samples $\{x_i\}$ are generated according to $p_0$:

$$
\mathbb{E}[x_i] = \mathbb{E}[X] \quad \mathrm{var}[x_i] = \mathrm{var}[X]
$$

Then, the average value can converge to the expectation:

$$
{\color{orangered}\bar{x}} = \frac{1}{n}\sum_{i=1}^n {\color{blue}x_i} \xrightarrow{n\to\infty} \mathbb{E}[X]
$$

![[../assets/Figure_Samples_Average.png|center|500]]

> [!NOTE] More
>
> - See [[MC example#Law of large numbers|the law of large numbers]].
> - code: [[#Figure Samples Average]]

### Case 2 (new)

The samples $\{x_i\}$ are generated according to another distribution $p_1$:

$$
p_1(X=+1)=0.8 \quad p_1(X=-1)=0.2
$$

The expectation is

$$
\mathbb{E}_{X\sim p_1}[X] = (+1)\cdot 0.8 + (-1)\cdot 0.2 = 0.6
$$

If we use the average of the samples, then without suprising

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i \xrightarrow{n\to\infty} \mathbb{E}_{X\sim p_1}[X] = 0.6 \neq \mathbb{E}_{X\sim p_0}[X] = 0
$$

> [!faq] Can we use $\{x_i\}\sim p_1$ to estimate $\mathbb{E}_{X\sim p_0}[X]$?
>
> - Why to do that? We want to estimate $\mathbb{E}_{A\sim\pi}$ where $\pi$ is the target policy based on the sample of a behavior policy $\beta$.(off-policy: get $\mathbb{E}_{A\sim\beta}$, want $\mathbb{E}_{A\sim\pi}$)
> - How to do that? We can't directly using $\bar{x}$ above, we need to re-weight the samples by the ratio of the target policy and the behavior policy, see [[#Importance sampling]].

## Importance sampling

Note that

$$
\mathbb{E}_{X\sim p_0}[X] = \sum_x p_0(x)x = \sum_x p_1(x)\underbrace{\frac{p_0(x)}{p_1(x)}x}_{f(x)} = \mathbb{E}_{X\sim p_1}\left[\underbrace{\frac{p_0(X)}{p_1(X)}X}_{f(X)}\right]
$$

Then we can estimate $\mathbb{E}_{X\sim p_0}[X]$ by estimating $\mathbb{E}_{X\sim p_1}[f(X)]$.

How to estimate $\mathbb{E}_{X\sim p_1}[f(X)]$? Easy. Let

$$
\bar{f} = \frac{1}{n}\sum_{i=1}^n f(x_i), x_i\sim p_1 \xrightarrow{n\to\infty} \mathbb{E}_{X\sim p_1}[f(X)]
$$

Therefore, $f$ is a good approximation for $\mathbb{E}_{X\sim p_1}[f(X)] = \mathbb{E}_{X\sim p_0}[X]$.

$$
\mathbb{E}_{X\sim p_0}[X] \approx \bar{f} = \frac{1}{n}\sum_{i=1}^n \underbrace{\frac{p_0(x_i)}{p_1(x_i)}x_i}_{f(x_i)} = \frac{1}{n}\sum_{i=1}^n \underbrace{\color{blue}\frac{p_0(x_i)}{p_1(x_i)}}_{\color{blue}\text{importance weight}}x_i
$$

- If $p_1(x_i) = p_0(x_i)$, the importance weight is one and $\bar{f}$ becomes $\bar{x}$.
- If $p_0(x_i) \ge p_1(x_i)$, $x_i$ can be more often sampled by $p_0$ than $p_1$. The importance weight $> 1$ can emphasize the importance of this sample, vice versa.

> [!faq] 你可能会问：如果都知道$p_0$和$p_1$了，为什么不直接计算$p_0$的期望呢（还搁这计算$\bar{f}$）？
>
> 1. 当x是离散的时候：需要注意的是，我们有时候是获得不了all x的，只能一个一个采样获得x(或者从replay buffer里面采样一个batch)，我们可以用到重要性采样了来更新我们整体的期望。
> 2. 当x是连续时：比如下一节[[AC DPG]]就开始介绍连续action应该怎么做，此时我们要做整个action space空间上的动作概率($\pi,\beta$)积分是非常困难的，但是如果只是获取某一个特定动作的概率就简单不少（TD，determinisitic），此时我们就可以用重要性采样来对当前的梯度进行修正（$\pi(A|S,\theta)/\beta(A|S)$），更多连续的细节可以参考Sutton书中的13.7节。

### TL;DR

> [!tldr] 一句话总结
>
> 当我们用一个分布$p_1$的样本去估计另一个分布$p_0$的期望时，我们需要用$p_0$和$p_1$的比值作为权重来调整样本的平均值。就element-wise的角度而言，我们就是拿将第i个样本除以$p_1(i)$再乘以$p_0(i)$就可以了。

If $\{x_i\}\sim p_1$, then

$$
\begin{align*}
{\color{blue}\bar{x}} = \frac{1}{n}\sum_{i=1}^n {\color{orangered}x_i} \xrightarrow{n\to\infty} \mathbb{E}_{\color{blue}X\sim p_1}[X] \\
{\color{green}\bar{f}} = \frac{1}{n}\sum_{i=1}^n \frac{p_0({\color{orangered}x_i})}{p_1({\color{orangered}x_i})}{\color{orangered}x_i} \xrightarrow{n\to\infty} \mathbb{E}_{\color{green}X\sim p_0}[X] \\
\end{align*}
$$

![[../assets/Figure_Importance_Sampling.png|center|500]]

> code: [[#Figure Importance Sampling]]

## Theorem of off-policy policy gradient

- Suppose $\beta$ is the behavior policy that generates experience samples.
- Our goal is to use these samples to update the target policy $\pi$ that can optimize the metric
  $$
  J(\theta) = \sum_{s\in\mathcal{S}} d_\beta(s) v_\pi(s) = \mathbb{E}_{S\sim d_\beta}[v_\pi(S)]
  $$
  where $d^{\beta}$ is the stationary distribution under policy $\beta$.

In the discounted case where $\gamma\in(0,1)$, the gradient of $J(\theta)$ is

$$
\begin{align*}
    \nabla_\theta J(\theta) &= \mathbb{E}_{S\sim \rho, {\color{red}A\sim\pi}}\left[q_\pi(S,A)\nabla_\theta \ln \pi(A|S,\theta)\right] \\
    &= \mathbb{E}_{S\sim \rho, {\color{blue}A\sim\beta}}\left[\frac{\color{red}\pi(A|S,\theta)}{\color{blue}\beta(A|S)}q_\pi(S,A)\nabla_\theta \ln \pi(A|S,\theta)\right] \\
\end{align*}
$$

where $\beta$ is the behavior policy and $\rho$ is the state distribution.

> 我们这里的$\rho$和之前所提及的on-policy distribution $\mu$做了区分，这里是off-policy的

## Algorithm of off-policy actor-critic

The corresponding stochastic gradient-ascent algorithm is

$$
\theta_{t+1} = \theta_t + \alpha_\theta
    \frac{\color{red}\pi(a_t|s_t,\theta_t)}{\color{blue}\beta(a_t|s_t)}
    {\color{violet}(q_t(s_t,a_t) - v_t(s_t))}
    {\color{green}\nabla_\theta \ln \pi(a_t|s_t,\theta_t)}
$$

Similar to the on-policy case,

$$
{\color{violet}(q_t(s_t,a_t) - v_t(s_t))} \approx r_t + \gamma v_t(s_{t+1}) - v_t(s_t) \doteq \delta_t(s_t,a_t)
$$

Then, the algorithm becomes

$$
\theta_{t+1} = \theta_t + \alpha_\theta
    \frac{\color{red}\pi(a_t|s_t,\theta_t)}{\color{blue}\beta(a_t|s_t)}
    {\color{violet}\delta_t(s_t,a_t)}
    {\color{green}\nabla_\theta \ln \pi(a_t|s_t,\theta_t)}
$$

## Implementation

Compared with [[AC A2C#Implementation]]

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Off-Policy Actor-Critic with importance sampling} \\
& \textbf{Initialization: } \\
& \quad \text{Policy $\pi(a|s,\theta)$ parameters } \theta_0, \text{ value function $v(s,w)$ parameters } w_0, \\
& \quad \text{given behavior policy }\beta(a|s).\; \alpha_\theta, \alpha_w > 0. \\
& \textbf{For each episode, do:} \\
& \quad \text{Initialize state } s_0. \\
& \quad \text{Select action } a_0 \sim \beta(a|s_0). \\
& \quad \textbf{While } s_t \text{ is not terminal, do:} \\
& \quad \quad \text{Execute } a_t \text{, observe } r_{t+1}, s_{t+1}. \\
& \quad \quad \text{Select } a_{t+1} \sim \beta(a|s_{t+1}). \\
& \quad \quad \textbf{Advantage (TD Error):} \\
& \quad \quad \quad \delta_t = r_{t+1} + \gamma v(s_{t+1}, w_t) - v(s_t, w_t) \\
& \quad \quad \textbf{Importance Sampling:} \\
& \quad \quad \quad \delta_t = \frac{\pi(a_t|s_t, \theta_t)}{\beta(a_t|s_t)} \delta_t \\
& \quad \quad \textbf{Actor (Policy Update):} \\
& \quad \quad \quad \theta_{t+1} \gets \theta_t + \alpha_\theta \delta_t \nabla_\theta \ln \pi(a_t|s_t, \theta_t) \\
& \quad \quad \textbf{Critic (Value Update):} \\
& \quad \quad \quad w_{t+1} \gets w_t + \alpha_w \delta_t \nabla_w v(s_t, w_t) \\
& \quad \quad s_t \gets s_{t+1}, \; a_t \gets a_{t+1} \\
\end{align*}}
$$

## Later

discrete action space --> [[AC DPG|continuous action space]]

## Appendix

### Figure Samples Average

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate random values +1 or -1, with probability 0.5 for each
np.random.seed(1337)  # Set random seed to ensure reproducibility
num_samples = 200
samples = np.random.choice([1, -1], size=num_samples)

# Calculate the average
# cumulative_avg = np.cumsum(samples) / np.arange(1, num_samples + 1)
cumulative_avg = np.zeros(num_samples)
mean = 0  # Initial mean
for k in range(1, num_samples + 1):
    mean = mean - (1 / k) * (mean - samples[k - 1])
    cumulative_avg[k - 1] = mean

# Create plot
plt.figure(figsize=(6, 4))
plt.scatter(range(num_samples), samples, marker='d', facecolors='none', edgecolors='blue', label="samples")
plt.plot(range(num_samples), cumulative_avg, color='orangered', label="average", linewidth=2)

# Turn off grid
plt.grid(False)

# Add a gray dashed line at Value = 0
plt.axhline(y=0, color='gray', linestyle=':', alpha=0.6)

# Set legend and labels
plt.xlabel("Sample index")
plt.ylabel("Value")
plt.legend()
plt.ylim(-2, 2)

plt.title("Samples and Average Value")
# plt.show()
plt.savefig("Figure_Samples_Average.png", dpi=300, bbox_inches='tight')
```

### Figure Importance Sampling

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate random values +1 or -1, with probability 0.5 for each
np.random.seed(42)  # Set random seed to ensure reproducibility
num_samples = 200
samples = np.random.choice([1, -1], size=num_samples, p=[0.8, 0.2])

# Calculate the average
avg = np.zeros(num_samples)
mean = 0  # Initial mean
for i, sample in enumerate(samples):
    alpha = 1 / (i + 1)
    mean = mean - alpha * (mean - sample)
    avg[i] = mean

# Importance sampling
# Calculate the average using importance sampling
avg_imp = np.zeros(num_samples)
mean_imp = 0  # Initial mean
for i, sample in enumerate(samples):
    alpha = 1 / (i + 1)
    # Update the mean using importance sampling
    ratio = 0.5 / (0.8 if sample == 1 else 0.2)
    mean_imp = mean_imp - alpha * (mean_imp - sample) * ratio
    avg_imp[i] = mean_imp

# Create plot
plt.figure(figsize=(6, 4))
plt.scatter(range(num_samples), samples, marker='o', facecolors='none', edgecolors='orangered', label="samples")
plt.plot(range(num_samples), avg, label="average", linestyle=':')
plt.plot(range(num_samples), avg_imp, label="importance sampling", color='green')

# Turn off grid
plt.grid(False)

# Add a gray dashed line at Value = 0
plt.axhline(y=0, color='gray', linestyle=':', alpha=0.6)

# Set legend and labels
plt.xlabel("Sample index")
plt.ylabel("Value")
plt.legend()
plt.ylim(-2.5, 2.5)

plt.title("Importance Sampling")
# plt.show()
plt.savefig("Figure_Importance_Sampling.png", dpi=300, bbox_inches='tight')
```
