# Monte-Carlo Policy Gradient(REINFORCE)

## Introduction

1. The gradient-ascent algorithm maximizing $J(\theta)$ is
    $$
    \begin{align*}
    \theta_{t+1} &= \theta_t + \alpha \nabla_\theta J(\theta_t) \\
    &= \theta_t + \alpha \mathbb{E} \left[q_\pi(S_t, A_t) \nabla_\theta \ln \pi(A_t|S_t, \theta_t) \right]
    \end{align*}
    $$
2. Since the true gradient is unknown, we can replace it by a stochastic one:
    $$
    \begin{align*}
    \theta_{t+1} &= \theta_t + \alpha q_\pi(s_t, a_t) \nabla_\theta \ln \pi(a_t|s_t, \theta_t)
    \end{align*}
    $$
3. Furthermore, since $q_\pi$ is unknown, it can be replaced by an estimate:
    $$
    \begin{align*}
    \theta_{t+1} &= \theta_t + \alpha {\color{blue}q_t(s_t, a_t)} \nabla_\theta \ln \pi(a_t|s_t, \theta_t)
    \end{align*}
    $$

## Implementation

If $q_\pi$ is estimated by Monte Carlo estimation, then the algorithm is called REINFORCE.

## Version 1

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Policy Gradient by Monte Carlo (REINFORCE)} \\
& \textbf{Initialization: } \text{Initial parameter } \theta, \gamma \in (0,1), \alpha>0\\
& \textbf{For each episode, do:} \\
& \quad \text{Generate episode } s_0, a_0, r_1, s_1, \ldots, s_{T-1}, a_{T-1}, r_T \text{ following } \pi(\theta). \\
& \quad \textbf{For } t = 0, 1, \ldots, T-1: \\
& \quad \quad \text{Value update: } q_t(s_t, a_t) = \sum_{k=t+1}^T \gamma^{k-t-1} r_k \\
& \quad \quad \text{Policy update: } \theta \leftarrow \theta + \alpha q_t(s_t, a_t) \nabla_\theta \ln \pi(a_t|s_t, \theta)  \\
\end{align*}}
$$

## Version 2

可以看到上面计算g时很多地方都是重复计算了，我们优化这部分的计算，同时我们按照[[../appendix/policy_gradient_proof#Conclusion|之前的想法]]引入常数C，使得最终的更新公式变得更加简洁：

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Policy Gradient by Monte Carlo (REINFORCE)} \\
& \textbf{Initialization: } \text{Initial parameter } \theta, \gamma \in (0,1), \alpha>0, C=1/(1-\gamma)\\
& \textbf{For each episode, do:} \\
& \quad G = 0 \\
& \quad \text{Generate episode } s_0, a_0, r_1, s_1, \ldots, s_{T-1}, a_{T-1}, r_T \text{ following } \pi(\theta). \\
& \quad \textbf{For } t = T-1, T-2, \ldots, 0: \\
& \quad \quad \text{Value update: } G = \gamma G + r_{t+1} \\
& \quad \quad \text{Policy update: } \theta \leftarrow \theta + \alpha C G \nabla_\theta \ln \pi(a_t|s_t, \theta) \\
\end{align*}}
$$

> [!NOTE] 复习：MC是offline的
>
> 我们这里是不能做到边收集数据边更新的，一定要等episode结束之后才能更新。后面介绍TD版本的方法就可以做incremental update(online)了

## Remarks

### How to do sampling?

$$
\mathbb{E}_{S_t\sim\mu,A_t\sim\pi} \left[q_\pi(S_t, A_t) \nabla_\theta \ln\pi(A_t|S_t, \theta)\right] \longrightarrow  q_\pi(s_t, a_t) \nabla_\theta \ln\pi(a_t|s_t, \theta)
$$

- How to sample $S_t$?
  - $S_t \sim \mu$, where the on-policy distribution $\mu$ is a long-run behavior under $\pi$.
  - In practice, people usually do not care about it.
- How to sample $A_t$?
  - $A_t \sim \pi(A_t|S_t, \theta)$. Hence, $a_t$ should be sampled following $\pi(\theta_t)$ at $s_t$.
  - Therefore, policy gradient methods are on-policy.

### How to interpret this algorithm?

Since

$$
\nabla_\theta \ln \pi(a_t|s_t, \theta) = \frac{\nabla_\theta \pi(a_t|s_t, \theta)}{\pi(a_t|s_t, \theta)}
$$

the algorithm can be rewritten as

$$
\begin{align*}
\theta_{t+1} &= \theta_t + \alpha q_t(s_t, a_t) \nabla_\theta \ln \pi(a_t|s_t, \theta)  \\
&= \theta_t + \alpha q_t(s_t, a_t) \frac{\nabla_\theta \pi(a_t|s_t, \theta)}{\pi(a_t|s_t, \theta)} \\
&= \theta_t + \alpha \underbrace{\left(
    \frac{q_t(s_t, a_t)}{\pi(a_t|s_t, \theta)}
\right)}_{\color{red}\beta_t} \nabla_\theta \pi(a_t|s_t, \theta) \\
&= \theta_t + \alpha {\color{red}\beta_t} \nabla_\theta \pi(a_t|s_t, \theta)
\end{align*}
$$

> 这里对$\pi$用一下泰勒一次展开

When $\theta_{t+1} - \theta_{t}$ is sufficientlt small:

$$
\begin{align*}
\pi(a_t|s_t, \theta_{t+1}) &\approx \pi(a_t|s_t, \theta_t) + (
    \nabla_\theta \pi(a_t|s_t, \theta_t)
)^T (\theta_{t+1} - \theta_t) \\
&= \pi(a_t|s_t, \theta_t) + (
    \nabla_\theta \pi(a_t|s_t, \theta_t)
)^T \alpha {\color{red}\beta_t} \nabla_\theta \pi(a_t|s_t, \theta) && (\text{substitute }\theta_{t+1}-\theta_{t}) \\
&= \pi(a_t|s_t, \theta_t) + \alpha {\color{red}\beta_t} \|\nabla_\theta \pi(a_t|s_t, \theta_t)\|^2 && (\text{rearrange terms}) \\
\end{align*}
$$

**Interpretation**:

- If $q_t(s_t, a_t) > 0 \rightarrow \beta_t > 0$, then the probability of choosing $(s_t, a_t)$ is increased.
  $$
  \pi(a_t|s_t, \theta_{t+1}) > \pi(a_t|s_t, \theta_t)
  $$
- If $q_t(s_t, a_t) < 0 \rightarrow \beta_t < 0$, then the probability of choosing $(s_t, a_t)$ is decreased.
  $$
  \pi(a_t|s_t, \theta_{t+1}) < \pi(a_t|s_t, \theta_t)
  $$

$\beta_t$ can balance exploration and exploitation.

- $q_t(s_t, a_t)\uparrow$ ---> $\beta_t\uparrow$ ---> $\pi(a_t|s_t, \theta_{t+1})\uparrow$, intends to **exploit** actions with greater values.
- $\pi(a_t|s_t, \theta)\downarrow$ ---> $|\beta_t|\uparrow$ ---> $|\pi(a_t|s_t, \theta_{t+1})-\pi(a_t|s_t, \theta_{t})|\uparrow$, intends to **explore** actions with lower probabilities if q>0, intends to **give up** actions with lower probabilities if q<0.

