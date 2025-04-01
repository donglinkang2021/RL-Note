# Sarsa with Value Function

## Introduction

So far, we merely considered state value estimation. That is

$$
\hat{v}(s) \approx v_\pi(s), \quad s\in\mathcal{S}
$$

To search for optimal policies, we need to estimate action values.

The Sarsa algorithm with value function approximation is

$$
w_{t+1} = w_t + \alpha_t \left[ r_{t+1} + \gamma \hat{q}(s_{t+1}, a_{t+1}, w_t) - \hat{q}(s_t, a_t, w_t) \right] \nabla_w \hat{q}(s_t, a_t, w_t)
$$

This is the same as [[VF state value#Optimization algorithms|the algorithm we introduced previously]] in this lecture except that $v$ is replaced by $q$.

> [!tldr] Core Idea
>
> Replace $\hat{v}(s, w)$ with $\hat{q}(s, a, w)$ in [[VF state value#Optimization algorithms|VF state value]].

## Implementation

> 可以对比[[TD Sarsa#Implementation]]的实现来看这里的改进

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{SARSA with Function Approximation and } \varepsilon\text{-Greedy} \\
& \textbf{Initialization: } \text{Initial parameters } \mathbf{w}_0, \text{ policy } \pi_0(a|s) \text{, step size } \alpha \in (0,1], \text{ discount factor } \gamma. \\
& \textbf{For each episode, do:} \\
& \quad \text{Initialize state } s_0. \\
& \quad \text{Select action } a_0 \text{ using } \pi_0(s_0). \\
& \quad \textbf{While } s_t \text{ is not the target state, do:} \\
& \quad \quad \text{Execute } a_t \text{, observe } r_{t+1}, s_{t+1}. \\
& \quad \quad \text{Select } a_{t+1} \text{ using } \pi_t(s_{t+1}). \\
& \quad \quad \text{Update parameters (update q-value):} \\
& \quad \quad \quad \mathbf{w}_{t+1} \gets \mathbf{w}_t + \alpha \left[ r_{t+1} + \gamma \hat{q}(s_{t+1}, a_{t+1}, \mathbf{w}_t) - \hat{q}(s_t, a_t, \mathbf{w}_t) \right] \nabla_{\mathbf{w}} \hat{q}(s_t, a_t, \mathbf{w}_t) \\
& \quad \quad \text{Update policy for } s_t: \\
& \quad \quad \quad \pi_{t+1}(a|s_t) \gets \begin{cases}
1 - \varepsilon + \frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{if } a = \arg\max_{a'} \hat{q}(s_t, a', \mathbf{w}_{t+1}) \\
\frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{otherwise}
\end{cases} \\
& \quad \quad s_t \gets s_{t+1}, \; a_t \gets a_{t+1} \\
\end{align*}}
$$
