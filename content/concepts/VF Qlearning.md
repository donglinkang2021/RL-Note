# Q-learning with Value Function

## Introduction

The Q-learning algorithm with value function approximation is

$$
w_{t+1} = w_t + \alpha_t \left[ r_{t+1} + \gamma \max_{a' \in \mathcal{A}(s_{t+1})} \hat{q}(s_{t+1}, a', w_t) - \hat{q}(s_t, a_t, w_t) \right] \nabla_w \hat{q}(s_t, a_t, w_t)
$$

> [!tldr] Core Idea
>
> Replace $\hat{q}(s_{t+1}, a_{t+1}, w_t)$ with $\max_{a' \in \mathcal{A}(s_{t+1})} \hat{q}(s_{t+1}, a', w_t)$ in [[VF Sarsa#Introduction|VF Sarsa]].

## Implementation

> Compared with [[TD Qlearning#Version 1]] and [[TD Qlearning#Version 3]]

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Q-learning with Function Approximation and } \varepsilon\text{-Greedy} \\
& \textbf{Initialization: } \text{Initial parameters } \mathbf{w}_0, \text{ policy } \pi_0(a|s) \text{, step size } \alpha \in (0,1], \text{ discount factor } \gamma. \\
& \textbf{For each episode, do:} \\
& \quad \text{Initialize state } s_0. \\
& \quad \text{Select action } a_0 \text{ using } \pi_0(s_0). \\
& \quad \textbf{While } s_t \text{ is not the target state, do:} \\
& \quad \quad \text{Execute } a_t \text{, observe } r_{t+1}, s_{t+1}. \\
& \quad \quad \text{Select } a_{t+1} \text{ using } \pi_t(s_{t+1}). \\
& \quad \quad \text{Update parameters (update q-value):} \\
& \quad \quad \quad \mathbf{w}_{t+1} \gets \mathbf{w}_t + \alpha \left[ r_{t+1} + \gamma \max_{a' \in \mathcal{A}(s_{t+1})} \hat{q}(s_{t+1}, a', w_t) - \hat{q}(s_t, a_t, \mathbf{w}_t) \right] \nabla_{\mathbf{w}} \hat{q}(s_t, a_t, \mathbf{w}_t) \\
& \quad \quad \text{Update policy for } s_t: \\
& \quad \quad \quad \pi_{t+1}(a|s_t) \gets \begin{cases}
1 - \varepsilon + \frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{if } a = \arg\max_{a'} \hat{q}(s_t, a', \mathbf{w}_{t+1}) \\
\frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{otherwise}
\end{cases} \\
& \quad \quad s_t \gets s_{t+1}, \; a_t \gets a_{t+1} \\
\end{align*}}
$$

> [!NOTE] 一些观点
>
> 赵老师的PPT中说上面这个算法是on-policy的，但自己觉得不对，我觉得是off-policy的，理由如下：
>
> - behavior policy: $\varepsilon$-greedy $\arg \max \hat{q}$
> - target policy: $\arg \max \hat{q}$
>
> 两个policy不一样，所以是off-policy的
