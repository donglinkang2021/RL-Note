## Introduction

Up to now, the policies used in the policy gradient methods are all stochastic since $\pi(a|s,\theta) > 0$ for every $(s,a)$.

Can we use deterministic policies in the policy gradient methods? The benefit is that it can handle **continuous action spaces**.

The ways to represent a policy:

- Up to now, a general policy is denoted as $\pi(a|s,\theta)\in[0,1]$, which can be either stochastic or deterministic.
- Now, the deterministic policy is specifically denoted as
  $$
  a=\mu(s,\theta)\doteq\mu(s)
  $$
  - $\mu$ is a mapping from $\mathcal{S}$ to $\mathcal{A}$.
  - $\mu$ can be represented by, for example, a neural network with the input as $s$, the output as $a$, and the parameter as $\theta$.
  - We may write $\mu(s,\theta)$ in short as $\mu(s)$.

> [!NOTE] 一些理解
>
> 之前都是可以直接输入一个state，然后输出一个action的概率分布，因为我的action是离散的（比如输出机器人应该是上下左右），而正因为是离散的，所以每个动作都有一定概率会被选中；但是如果当需要输出的action是连续的（比如输出机器人的速度），此时更像一个回归问题了（我们输出的只能是一个速度，而不是几个速度再概率采样这样子，因为速度是连续的，有无数个速度在定义域中），那也就是确定性策略。
>
> 确定性策略的情况下，我们如果要获得对应的动作概率的话，可以用高斯分布来实现（Sutton书中的13.7节说了证怎么求得概率）

## Theorem of deterministic policy gradient

- The policy gradient theorems introduced before are merely valid for stochastic policies.
- If the policy must be deterministic, we must derive a new policy gradient theorem.
- The ideas and procedures are similar.

Consider the metric of average state value in the discounted case:

$$
J(\theta) = \mathbb{E}[v_\mu(s)] = \sum_{s\in\mathcal{S}} d_0(s) v_\mu(s)
$$

where $d_0(s)$ is a probability distribution satisfying $\sum_{s\in\mathcal{S}} d_0(s) = 1$.

- $d_0$ is selected to be independent of $\theta$. The gradient in this case is easier to calculate.
- There are two special yet important cases of selecting $d_0$.
  - The first special case is that $d_0(s_0) = 1$ and $d_0(s\neq s_0) = 0$, where $s_0$ is a specific starting state of interest.
  - The second special case is that $d_0$ is the stationary distribution of a behavior policy that is different from $\mu$.

In the discounted case where $\gamma\in(0,1)$, the gradient of $J(\theta)$ is

$$
\begin{align*}
    \nabla_\theta J(\theta)
    &= \sum_{s\in\mathcal{S}} \rho_\mu(s) \nabla_\theta \mu(s) (\nabla_a q_\mu(s,a))|_{a=\mu(s)} \\
    &= \mathbb{E}_{S\sim\rho_\mu}\left[
        \nabla_\theta \mu(S) (\nabla_a q_\mu(S,a))|_{a=\mu(S)}
    \right]
\end{align*}
$$

Here $\rho_\mu$ is the state distribution under policy $\mu$.

One important difference from the stochastic case:

- The gradient does not involve the distribution of the action $A$.
- As a result, the deterministic policy gradient method is off-policy.

## Algorithm of deterministic policy gradient

Based on the policy gradient, the gradient-ascent algorithm for maximizing $J(\theta)$ is:

$$
\begin{align*}
    \theta_{t+1} &= \theta_t + \alpha_\theta \nabla_\theta J(\theta) \\
    &= \theta_t + \alpha_\theta \mathbb{E}_{S\sim\rho_\mu}\left[
        \nabla_\theta \mu(S) (\nabla_a q_\mu(S,a))|_{a=\mu(S)}
    \right]
\end{align*}
$$

The corresponding stochastic gradient-ascent algorithm is

$$
\theta_{t+1} = \theta_t + \alpha_\theta \nabla_\theta \mu(s_t) (\nabla_a q_\mu(s_t,a))|_{a=\mu(s_t)}
$$

## Implementation

Compared with [[AC QAC#Implementation]]

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Deterministic Actor-Critic} \\
& \textbf{Initialization: } \\
& \quad \text{Policy $\mu(s,\theta)$ parameters } \theta_0, \text{ value function $q(s,a,w)$ parameters } w_0, \\
& \quad \text{given behavior policy }\beta(a|s).\; \alpha_\theta, \alpha_w > 0. \\
& \textbf{For each episode, do:} \\
& \quad \text{Initialize state } s_0. \\
& \quad \text{Select action } a_0 \sim \beta(a|s_0). \\
& \quad \textbf{While } s_t \text{ is not terminal, do:} \\
& \quad \quad \text{Execute } a_t \text{, observe } r_{t+1}, s_{t+1}. \\
& \quad \quad \text{Select } a_{t+1} \sim \beta(a|s_{t+1}). \\
& \quad \quad \textbf{TD Error:} \\
& \quad \quad \quad \delta_t = r_{t+1} + \gamma q(s_{t+1}, \mu(s_{t+1},\theta_t), w_t) - q(s_t, a_t, w_t) \\
& \quad \quad \textbf{Actor (Policy Update):} \\
& \quad \quad \quad \theta_{t+1} \gets \theta_t + \alpha_\theta \nabla_\theta \mu(s_t,\theta_t) (\nabla_a q_\mu(s_t,a,w_t))|_{a=\mu(s_t)}\\
& \quad \quad \textbf{Critic (Value Update):} \\
& \quad \quad \quad w_{t+1} \gets w_t + \alpha_w \delta_t \nabla_w q(s_t, w_t) \\
& \quad \quad s_t \gets s_{t+1}, \; a_t \gets a_{t+1} \\
\end{align*}}
$$

- $\mu(s,\theta)$ is deterministic target policy.
- $\pi(a|s,\theta)$ is stochastic behavior policy.
- This is an off-policy implementation where the behavior policy $\beta$ may be different from $\mu$.
- $\beta$ can also be replaced by $\color{blue}\mu+\text{noise}$.
- How to select the function to represent $q(s,a,w)$?
  - Linear function: $q(s,a,w) = \phi^T(s,a)w$ where $\phi(s,a)$ is the feature vector.
  - Neural networks: deep deterministic policy gradient (DDPG) method.
