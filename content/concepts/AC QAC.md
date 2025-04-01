# Simplest Q Actor Critic(QAC)

## Revisit

Revisit the idea of policy gradient introduced in the [[../09 Policy Gradient Methods|last lecture]].

1. A scalar metric $J(\theta)$, which can be $\bar{v}_\pi$ or $\bar{r}_\pi$.
2. The gradient-ascent algorithm maximizing $J(\theta)$ is
    $$
    \begin{align*}
        \theta_{t+1} &= \theta_t + \alpha \nabla_\theta J(\theta_t) \\
        &= \theta_t + \alpha \nabla_\theta \mathbb{E}_{S \sim \mu,A \sim \pi} \left[ q_\pi(S, A) \nabla_\theta \ln \pi(A|S, \theta) \right].
    \end{align*}
    $$
3. The stochastic gradient-ascent algorithm is
    $$
    \begin{align*}
        \theta_{t+1} &= \theta_t + \alpha {\color{red} q_t(s_t, a_t)} \nabla_\theta \ln \pi(a_t|s_t, \theta_t) .
    \end{align*}
    $$
    This expression is very important! We can directly see actor and critic from it:
    - This expression corresponds to actor!
    - The algorithm estimating ${\color{red} q_t(s_t, a_t)}$ corresponds to critic!

## How to get ${\color{red} q_t(s_t, a_t)}$?

So far, we have studied two ways to estimate action values:

1. **Monte Carlo learning**: If MC is used, the corresponding algorithm is called REINFORCE or Monte Carlo policy gradient.
2. **Temporal difference learning**: If TD is used, such kind of algorithms are usually called actor-critic.

> [!NOTE] Core Idea
>
> 用one-step difference(TD)代替G

## Implementation

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Q Actor-Critic (QAC) with On-Policy TD} \\
& \textbf{Initialization: } \\
& \quad \text{Policy parameters } \theta_0, \text{ value function parameters } w_0.\; \alpha_\theta, \alpha_w > 0. \\
& \textbf{For each episode, do:} \\
& \quad \text{Initialize state } s_0. \\
& \quad \text{Select action } a_0 \sim \pi(a|s_0, \theta_0). \\
& \quad \textbf{While } s_t \text{ is not terminal, do:} \\
& \quad \quad \text{Execute } a_t \text{, observe } r_{t+1}, s_{t+1}. \\
& \quad \quad \text{Select } a_{t+1} \sim \pi(a|s_{t+1}, \theta_t). \\
& \quad \quad \textbf{Actor (Policy Update):} \\
& \quad \quad \quad \theta_{t+1} \gets \theta_t + \alpha_\theta \cdot q(s_t, a_t, w_t) \cdot \nabla_\theta \ln \pi(a_t|s_t, \theta_t) \\
& \quad \quad \textbf{Critic (Value Update):} \\
& \quad \quad \quad \delta_t = r_{t+1} + \gamma q(s_{t+1}, a_{t+1}, w_t) - q(s_t, a_t, w_t) \\
& \quad \quad \quad w_{t+1} \gets w_t + \alpha_w \delta_t \nabla_w q(s_t, a_t, w_t) \\
& \quad \quad s_t \gets s_{t+1}, \; a_t \gets a_{t+1} \\
\end{align*}}
$$

- critic: [[VF Sarsa#Implementation|SARSA + value function approximation]]
- actor: [[PG REINFORCE|policy gradient]]
- Q Actor-Critic is the simplest actor-critic, reveals the core idea of AC

## Later

> [!NOTE] 这里存在的问题
>
> 因为是自己一直在评估自己，会导致q越来越高越来越高(bootstrap，自举)，所以这里需要引入一个基准(baseline)，使Q变成Q-baseline，也即advantage

Q Actor-Critic(QAC) --> [[AC A2C|Advantage Actor-Critic(A2C)]]
