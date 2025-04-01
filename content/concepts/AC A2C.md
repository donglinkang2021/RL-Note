# Advantage Actor Critic(A2C)

## Introduction

The [[PG metric gradient#Introduction|policy gradient theorem]] can be generalized to include a comparison of the action value to an arbitrary basline $b(s)$:

$$
\nabla_\theta J(\theta) \propto \sum_s \mu(s) \sum_a (q_\pi(s, a){\color{red}-b(s)}) \nabla_\theta \pi(a|s, \theta)
$$

The baseline can be any function as long as it does not vary with $a$; the equation remains valid because the subtracted quantity is zero:

$$
\begin{align*}
    \sum_a b(s) \nabla\pi(a|s,\theta) &= b(s) \sum_a \nabla\pi(a|s,\theta) && (\star) \\
    &= b(s) \nabla \sum_a \pi(a|s,\theta) && (\text{linearity of differentiation}) \\
    &= b(s) \nabla 1 = 0
\end{align*}
$$

## Baseline invariance

> [!NOTE] 注意到
>
> 上面的Intro中对引入baseline的过程进行了简单的介绍（refer from Sutton&Batto 13.4）：引入一个和action无关的随机变量或者函数仍然可以使原来的policy gradient保持原有的equation，并不改变任何之前所证明过的东西；下面我们就baseline的不变性来分析一下。

Property: the policy gradient is invarient to an additional baseline:

$$
\begin{align*}
    \nabla_\theta J(\theta) &= \mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        q_\pi(S,A)
        \nabla_\theta \ln \pi(A|S, \theta)
    \right] \\
    &= \mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        (q_\pi(S,A) {\color{blue} - b(S)})
        \nabla_\theta \ln \pi(A|S, \theta)
    \right]
\end{align*}
$$

Here the additional baseline $b(S)$ is a scalar function of $S$.

### Why is it valid?

Cause:

$$
\begin{align*}
    &\mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        (q_\pi(S,A) {\color{blue} - b(S)})
        \nabla_\theta \ln \pi(A|S, \theta)
    \right] \\
    =&\mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        q_\pi(S,A)
        \nabla_\theta \ln \pi(A|S, \theta)
    \right] - \underbrace{\color{blue}\mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        b(S)
        \nabla_\theta \ln \pi(A|S, \theta)
    \right]}_{0}\\
\end{align*}
$$

Details:

$$
\begin{align*}
    {\color{blue}\mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        b(S)
        \nabla_\theta \ln \pi(A|S, \theta)
    \right]}
    &= \sum_s \mu(s) b(s) \sum_a \pi(a|s,\theta) \nabla_\theta \ln \pi(a|s, \theta) \\
    &= \sum_s \mu(s) b(s) \sum_a \nabla_\theta \pi(a|s, \theta) \\
    &= \sum_s \mu(s) b(s) \nabla_\theta \sum_a \pi(a|s, \theta) \\
    &= \sum_s \mu(s) b(s) \nabla_\theta 1 = 0 \\
\end{align*}
$$

### Why is it useful?

The gradient is $\nabla_\theta J(\theta)=\mathbb{E}(X)$ where

$$
X \doteq (q_\pi(S,A) {\color{blue} - b(S)}) \nabla_\theta \ln \pi(A|S, \theta)
$$

- we have $\mathbb{E}(X)$ is invarient to $b(S)$ from [[#Why is it valid?|above]]
- we want that our $b(S)$ can minimize the $\mathrm{var}(X)$, usually, $b(S)=v_\pi(S)$ is a suboptimal baseline, see [[appendix/optimal_baseline|the derivation of the optimal baseline]]

> [!TLDR] 为什么要引入baseline
>
> 1. 引入baseline不改变$\mathbb{E}$，即不改变原有的policy gradient的equation
> 2. 引入optimal baseline的目的是为了减小$\mathrm{var}(X)$，通常选择$v_\pi(S)$作为baseline，我希望采样到的每个$X$都尽可能的接近$\mathbb{E}(X)$，这样就可以减小$\mathrm{var}(X)$

## Algorithm

The gradient-ascent algorithm is:

$$
\begin{align*}
    \theta_{t+1} &= \theta_t + \alpha \nabla_\theta J(\theta_t) \\
    &= \theta_t + \alpha \mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        {\color{blue}(q_\pi(S,A) - b(S))}
        \nabla_\theta \ln \pi(A|S, \theta_t)
    \right] \\
    &= \theta_t + \alpha \mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        {\color{blue}(q_\pi(S,A) - v_\pi(S))}
        \nabla_\theta \ln \pi(A|S, \theta_t)
    \right] \\
    &= \theta_t + \alpha \mathbb{E}_{S\sim\mu,A\sim\pi}\left[
        {\color{blue}\delta_\pi(S,A)}
        \nabla_\theta \ln \pi(A|S, \theta_t)
    \right] \\
\end{align*}
$$

where $\color{blue}\delta_\pi(S,A) \doteq q_\pi(S,A) - v_\pi(S)$ is called the $\color{blue}\text{advantage function}$.

The stochasitic version is:

$$
\begin{align*}
    \theta_{t+1} &= \theta_t + \alpha [q_t(s_t,a_t)-v_t(s_t)] \nabla_\theta \ln \pi(a_t|s_t, \theta_t) \\
    &= \theta_t + \alpha \delta_t(s_t, a_t) \nabla_\theta \ln \pi(a_t|s_t, \theta_t)
\end{align*}
$$

Refer to [[../07 Temporal-Difference Methods#A unified point of view|TD methods]], we can replace $q_\pi(s,a)$ by MC error or TD error:

$$
\begin{align*}
    &\mathbb{E}_{S\sim\mu,A\sim\pi}\left[
    {\color{violet}q_\pi(S,A)} - v_\pi(S) | S=s_t, A=a_t
\right] \\
    =&\begin{cases}
        \mathbb{E}\left[
            {\color{violet}G} - v_\pi(S) | S=s_t, A=a_t
        \right], & (\text{MC error}) \\
        \mathbb{E}\left[
            {\color{violet}R+\gamma v_\pi(S')} - v_\pi(S) | S=s_t, A=a_t
        \right], & (\text{TD error}) \\
    \end{cases}
\end{align*}
$$

So the algorithm can be written as TD version:

$$
\begin{align*}
    \theta_{t+1} &= \theta_t + \alpha (q_t(s_t,a_t)-v_t(s_t)) \nabla_\theta \ln \pi(a_t|s_t, \theta_t) \\
    &= \theta_t + \alpha (r_{t+1} + \gamma v_t(s_{t+1}) -v_t(s_t)) \nabla_\theta \ln \pi(a_t|s_t, \theta_t) \\
\end{align*}
$$

Benifit: only need one network to approximate $v_\pi(s)$ rather than two networks for $q_\pi(s,a)$ and $v_\pi(s)$.

> [!NOTE] Analysis
>
> Same as the analysis in [[PG REINFORCE#How to interpret this algorithm?|the last lecture]], we have $\beta_t=\delta_t(s_t,a_t)/\pi(a_t|s_t,\theta_t)$ can well balance exploration and exploitation, but what matters here is the relative value(advantage value) $\delta_t$ rather than the absolute value(action value) $q_t$.

## Implementation

The implementation is also simple, compared with [[AC QAC#Implementation]].

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Advantage Actor-Critic (A2C) with On-Policy TD} \\
& \textbf{Initialization: } \\
& \quad \text{Policy parameters } \theta_0, \text{ value function parameters } w_0.\; \alpha_\theta, \alpha_w > 0. \\
& \textbf{For each episode, do:} \\
& \quad \text{Initialize state } s_0. \\
& \quad \text{Select action } a_0 \sim \pi(a|s_0, \theta_0). \\
& \quad \textbf{While } s_t \text{ is not terminal, do:} \\
& \quad \quad \text{Execute } a_t \text{, observe } r_{t+1}, s_{t+1}. \\
& \quad \quad \text{Select } a_{t+1} \sim \pi(a|s_{t+1}, \theta_t). \\
& \quad \quad \textbf{Advantage (TD Error):} \\
& \quad \quad \quad \delta_t = r_{t+1} + \gamma v(s_{t+1}, w_t) - v(s_t, w_t) \\
& \quad \quad \textbf{Actor (Policy Update):} \\
& \quad \quad \quad \theta_{t+1} \gets \theta_t + \alpha_\theta \delta_t \nabla_\theta \ln \pi(a_t|s_t, \theta_t) \\
& \quad \quad \textbf{Critic (Value Update):} \\
& \quad \quad \quad w_{t+1} \gets w_t + \alpha_w \delta_t \nabla_w v(s_t, w_t) \\
& \quad \quad s_t \gets s_{t+1}, \; a_t \gets a_{t+1} \\
\end{align*}}
$$

- on-policy
- $\pi$ is stochastic, no need to use $\epsilon$-greedy

## Later

on-policy -->  [[AC off-policy|off-policy]]
