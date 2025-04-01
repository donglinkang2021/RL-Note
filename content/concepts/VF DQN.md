# Deep Q-network(DQN)

## Introduction

**Deep** Q-learning or deep Q-**network** (DQN) is one of the earliest and most successful algorithms that introduce deep neural networks into reinforcement learning. 

The role of neural networks is to be a **nonlinear function approximator** (mentioned [[VF example#Every coin has two sides|before]]). Different from the following Q-learning algorithm:

$$
w_{t+1} = w_t + \alpha_t \left[ r_{t+1} + \gamma \max_{a' \in \mathcal{A}(s_{t+1})} \hat{q}(s_{t+1}, a', w_t) - \hat{q}(s_t, a_t, w_t) \right] \nabla_w \hat{q}(s_t, a_t, w_t)
$$

## Loss Function

DQN aims to minimize the objective/loss function:

$$
J(w) = \mathbb{E} \left[ \left( R + \gamma \max_{a \in \mathcal{A}(S')} \hat{q}(S', a, w) - \hat{q}(S, A, w) \right)^2 \right]
$$

where $(S, A, R, S')$ are random variables.

> [!NOTE] 对$\mathbb{E}$的符号的理解
>
> - 如果是$\mathbb{E}_p$，表示对于分布$p$的期望
> - 如果是$\mathbb{E}$，没有写出下标，表示对于当前的分布的期望，当前分布一般都指的是括号中大写的字母，如$S, A, R, S'$
> - 上面形式其实也可以写成：
>   $$
>   J(w) = \mathbb{E}_{\color{red}s, a, r, s'} \left[ \left( {\color{red}r} + \gamma \max_{a \in \mathcal{A}({\color{red}s'})} \hat{q}({\color{red}s'}, a, w) - \hat{q}({\color{red}s}, {\color{red}a}, w) \right)^2 \right]
>   $$

## Minimize loss function

> [!tldr] Core Idea
>
> 先暂时固定之前网络的参数输出target, 再和现在网络参数的输出output，两个做bellman mse loss，然后再更新网络参数

- To calculate the gradient of the objective function
  $$
    J(w) = \mathbb{E} \left[ \left( R + \gamma \max_{a \in \mathcal{A}(S')} \hat{q}(S', a, w) - \hat{q}(S, A, w) \right)^2 \right]
  $$
  the parameter $w$ not only appears in $\hat{q}(S, A, w)$ but also in target
  $$
  y = R + \gamma \max_{a \in \mathcal{A}(S')} \hat{q}(S', a, w)
  $$
- Since the optimal $a$ depends on $w$,
  $$
  \nabla_w y \neq \gamma \max_{a \in \mathcal{A}(S')} \nabla_w \hat{q}(S', a, w)
  $$
- need to fix $w$ in $y$ when calculating the gradient (make the dependence above of $a$ on $w$ disappear)
- solution --> two networks:
  - main network: $\color{blue}\hat{q}(s, a, w)$
  - target network: $\color{red}\hat{q}(s, a, w_T)$, where $w_T$ is the fixed target network parameter
- objective function in this case:
  $$
  J = \mathbb{E} \left[ \left( R + \gamma \max_{a \in \mathcal{A}(S')} \color{red}\hat{q}(S', a, w_T) - \color{blue}\hat{q}(S, A, w) \right)^2 \right]
  $$
- gradient of $J$:
  $$
  \nabla_w J = \mathbb{E} \left[ 2 \left( R + \gamma \max_{a \in \mathcal{A}(S')} \color{red}\hat{q}(S', a, w_T) - \color{blue}\hat{q}(S, A, w) \right) \nabla_w \color{blue}\hat{q}(S, A, w) \right]
  $$
- basic idea of DQN: use gradient-descent algorithm to minimize the objective function
- optimization process involves some important techniques([[#Experience replay|Replay Buffer]], [[#Two Networks|Target Network]], etc.)

## Two Networks

- Two networks, a main network and a target network
- Let $w$ and $w_T$ denote the parameters of the main and target networks, respectively
  - set to be the same initially
- In every iteration, draw a mini-batch of samples $\{(s, a, r, s')\}$ from the [[#Experience replay|replay buffer]]
- For every $(s, a, r, s')$, calculate the desired output as
  $$
  y_T \doteq r + \gamma \max_{a \in \mathcal{A}(s')} \hat{q}(s', a, w_T)
  $$
  Therefore, obtain a mini-batch of data:
  $$
  \{(s, a, y_T)\}
  $$
- Use $\{(s, a, y_T)\}$ to train the network so as to minimize $(y_T - \hat{q}(s, a, w))^2$ (mseloss)

## Experience replay

- After we have collected some experience samples, we **do NOT** use these samples in the order they were collected(please remember the why we use [[TD state values#The idea of TD learning|TD learning]])
- Instead, we store them in a set, called replay buffer $\mathcal{B} = \{(s, a, r, s')\}$
- Every time we train the neural network, we can draw a mini-batch of random samples from the replay buffer
- The draw of samples, or called experience replay, should follow a uniform distribution

> [!faq] Why do we use experience replay? Why must follow a uniform distribution?
>
> **Answer**:
>
> 用这个方法可以天然地、数学地解决$J$中出现的$\mathbb{E}$的问题：
>
> $$
> J = \mathbb{E} \left[ \left( R + \gamma \max_{a \in \mathcal{A}(S')} \hat{q}(S', a, w) - \hat{q}(S, A, w) \right)^2 \right]
> $$
>
> - $R \sim p(R|S, A)$, $S' \sim p(S'|S, A)$: $R$ and $S$ are determined by the system model
> - $(S, A) \sim d$: $(S, A)$ is an index and treated as a single random variable
> - The distribution of the state-action pair $(S, A)$ is assumed to be uniform
>   - Why uniform distribution? Because no prior knowledge
>   - Can we use [[Stationary distribution|stationary distribution]] like before? No, since no policy is given
> - 但是我们并不是uniformly 搜集到state-action sample的，因为他们都是由特定policy consequently 产生的
> - 所以我们需要用replay buffer来存储这些sample，然后再uniformly sample出来(break the correlation between consequent samples)

## Revisit the tabular case

- Why does not tabular Q-learning require experience replay?
  - Because it does not require any distribution of $S$ or $A$
  - 之前的tabular case中我们总是用RM的方法来避免直接计算$\mathbb{E}$，而是用某一个sample的$(s,a,r,s')$就可以了，所以我们一直没用到distribution
- Why does Deep Q-learning involve distributions?
  - 由我们的loss funcion所决定的
  - define a scalar objective function $J(w) = \mathbb{E}[*]$, where $\mathbb{E}$ is for all $(S, A)$
  - tabular case aims to solve a set of equations(e.g. BE, BOE) for all $(s, a)$ (update weight one sample $(s, a)$ at a time)
  - deep case aims to optimize a scalar objective function (update weight for a mini-batch $(S, A)$ at a time)
- Can we use experience replay in tabular Q-learning?
  - Yes, we can. And more sample efficient

## Implementation

> 和 [NIPS2013workshop DQN](http://arxiv.org/abs/1312.5602)原论文算法不太一样

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Deep Q-learning with Experience Replay} \\
& \textbf{Initialization:} \\
& \quad \text{Replay memory } \mathcal{B} \text{ with capacity } N. \\
& \quad \text{Main network } q(s, a; \mathbf{w}) \text{ with random weights } \mathbf{w}. \\
& \quad \text{Target network } q(s, a; \mathbf{w}_T) \text{ (initially } \mathbf{w}_T = \mathbf{w}\text{).} \\
& \quad \text{Discount factor } \gamma, \text{ exploration probability } \epsilon, \text{ update interval } C. \\
& \textbf{For episode } = 1 \text{ to } M \textbf{, do:} \\
& \quad \text{Initialize state } s_1.\\
& \quad \textbf{For } t = 1 \text{ to } T \textbf{, do:} \\
& \quad \quad \text{Select action } a_t: \\
& \quad \quad \quad \text{With probability } \epsilon, \text{ choose random } a_t; \text{ else } a_t = \arg\max_{a} q(s_t, a; \mathbf{w}). \\
& \quad \quad \text{Execute } a_t \text{ in environment, observe reward } r_t \text{ and next state } s_{t+1}. \\
& \quad \quad \text{Store transition } (s_t, a_t, r_t, s_{t+1}) \text{ in } \mathcal{B}. \\
& \quad \quad \text{// if we do not have enough batch-size samples in } \mathcal{B} \text{, continue to next step} \\
& \quad \quad \text{Sample random minibatch } (s_j, a_j, r_j, s_{j+1}) \text{ from } \mathcal{B}. \\
& \quad \quad \textbf{For each transition in minibatch, do:} \\
& \quad \quad \quad y_j = \begin{cases}
    r_j & \text{If } s_{j+1} \text{ is terminal} \\
    r_j + \gamma \max_{a'} q(s_{j+1}, a'; \mathbf{w}_T) & \text{Otherwise}
\end{cases}\\
& \quad \quad \textbf{Update main network:} \\
& \quad \quad \quad \mathbf{w} \gets \mathbf{w} - \alpha \nabla_\mathbf{w} \left[ \frac{1}{|\text{batch}|} \sum (y_j - q(s_j, a_j; \mathbf{w}))^2 \right] \\
& \quad \quad \text{Update target network every } C \text{ steps:} \\
& \quad \quad \quad \text{If } t \mod C = 0, \text{ set } \mathbf{w}_T \gets \mathbf{w}. \\
& \quad \quad t \gets t + 1 \\
\end{align*}}
$$

> [!NOTE] 一些观点
>
> - 上面的版本就是off-policy的版本，因为我们的behavior policy和target policy明显是不一样的（或者从这个角度理解：我们永远都是从replay buffer中采样来学习的，符合off-policy这个名字）
> - 上面为什么没有写出policy-update的部分？和之前的理由是一样的[[TD Qlearning#Version 3]]，我们从大量的state-action pair中学到了optimal q-value，所以不需要再去更新policy了(直接对q-value进行argmax就可以得到policy)
