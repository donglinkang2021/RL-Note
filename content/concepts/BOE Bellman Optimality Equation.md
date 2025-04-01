# Bellman Optimality Equation

## Introduction

Bellman optimality equation (elementwise form):
$$
\begin{align*}
v(s)
& = {\color{blue}\max_\pi} \sum_a {\color{blue}\pi(a\mid s)} 
\left[\sum_r p(r\mid s, a) r + \gamma \sum_{s'}  p(s'\mid s,a) v(s')\right]
\quad \forall s \in \mathcal{S} \\
& = {\color{blue}\max_\pi} \sum_a {\color{blue}\pi(a\mid s)} q(s,a)\quad \forall s \in \mathcal{S} \\
\end{align*}
$$

- $p(r\mid s, a),p(s^\prime\mid s, a)$ are known
- $v(s),v(s')$ to be calculated
- $\pi(a\mid s)$ unknown to be optimized

> [!NOTE] 两个细节
>
> - **下标去哪了？**
>   会想起我们的Bellman equantion形式实际是
>   $$
>   {\color{red}v_\pi(s)} = \sum_a \pi(a\mid s) {\color{blue}q_\pi(s,a)}
>   $$
>   这里的最优公式为什么会下标$\pi$不见了呢，就是因为策略已经是确定的一个值（$\max_\pi v_\pi(s)$之后找到$\pi^*$），所以就不再依赖它了。
>
> - **$\max_\pi$是啥意思？**
>   这里的max是指相对与其它所有的$\pi$的当前的状态值都要大就可以了，实际上如果把$\pi$当成一个参数来看会更容易理解。假设有m个动作，我们就相当于每个状态有m个概率，通过分配概率的分布去调整状态值的大小，我们希望对于每个状态而言，都可以调整得出一个最大的状态值。

> [!hint] 矩阵形式
> $$
> \begin{align*}
> v &= \max_\pi (r_\pi + \gamma P_\pi v) \\
> &= \max_\pi \pi @ (P_r R + \gamma P_s v) \\
> &= \max_\pi \pi @ q \\
> \end{align*}
> $$

questions:

- have solutions? Existence
- how to solve? Algorithm
- solution unique? Uniqueness
- optimal? Optimality

## Maximization on the right-hand side

Fix all $v(s')$，and then $q(s,a)$ if fixed, solve $\pi$
$$
v(s) = {\color{blue}\max_\pi} \sum_a {\color{blue}\pi(a\mid s)} q(s,a)\quad \forall s \in \mathcal{S}
$$
Consider $\sum_a {\color{blue}\pi(a\mid s)}=1$, we have
$$
{\color{blue}\max_\pi} \sum_a {\color{blue}\pi(a\mid s)} q(s,a) = \max_{a\in\mathcal{A}(s)} q(s,a)\quad \forall s \in \mathcal{S}
$$
where the optimality is achieved when
$$
\pi(a\mid s) = \left\{
\begin{align*}
1\quad & a = a^* \\
0\quad & a\neq a^*
\end{align*}
\right.
$$
where $a^*=\mathrm{argmax}_a q(s,a)$.

> [!NOTE] 简单中文描述
> 对于当前状态$s$ --> 下一个状态$s'$
>
> 1. 首先固定下一个状态值，这样我们在求解的时候q值也是固定的了
> 2. 对于当前状态，假设我们有m个动作，要选择的m个动作的概率之和为1
> 3. 对于当前状态，我们又知道q值了，有m个q值，我们要求的当前状态值其实就是加权平均q值
> 4. 显然我们把权重都放在最大q值上即可有最大当前状态值

## Rewrite as v=f(v)

The BOE is $v = \max_\pi (r_\pi + \gamma P_\pi v)$, Let
$$
f(v)  := \max_\pi (r_\pi + \gamma P_\pi v)
$$
Then the BOE becomes
$$
v=f(v)
$$
where
$$
[f(v)]_s= v(s) = {\color{blue}\max_\pi} \sum_a {\color{blue}\pi(a\mid s)} q(s,a)\quad \forall s \in \mathcal{S}
$$
> Imagine the v is a vector, then $v(s)$ or $[f(v)]_s$ just selects the **s**th element

[[appendix/contraction_mapping_theorem|Preliminiary: Contraction mapping therom]]

## Solution

$$
v=f(v)=\max_\pi(r_\pi+\gamma P_\pi v)
$$

- $f(v)$ is a contraction mapping satisfying

$$
\left\|f(v_1)-f(v_2)\right\| \le \gamma \left\|v_1-v_2\right\|
$$

- where $\gamma$ is the discount rate
- **exists** a solution $v^*$
- solution is **unique**
- algo: $v_{k+1}=f(v_k)=\max_\pi(r_\pi+\gamma P_\pi v_k)$
- $\{v_k\}$ converges to $v^*$ **exponentially fast**

## Optimality

Suppose $v^*$ is the solution to BOE. It satisfies
$$
v^*=\max_\pi(r_\pi+\gamma P_\pi v^*)
$$
Suppose
$$
\pi^*=\arg \max_\pi(r_\pi+\gamma P_\pi v^*)
$$
Then
$$
v^*=r_{\pi^*}+\gamma P_{\pi^*} v^*
$$
policy optimality
$$
v^* = v_{\pi^*} \ge v_\pi, \quad \forall \pi
$$
Greedy Optimal Policy
$$
\pi^*(a\mid s)=
\left\{
\begin{align*}
1 \quad &a = a^*(s)\\
0 \quad &a\neq a^*(s)
\end{align*}
\right.\quad \forall s \in \mathcal{S}
$$
where

- $a^* = \arg \max_a q^*$
- $q^* = P_r R + \gamma P_s v^*$

$$
\begin{align*}
\pi^*(s) = \arg \max_\pi
\sum_a \pi(a \mid s)
\underbrace{
\left(
\sum_r
p(r\mid s,a)r
+
\gamma \sum_{s'}
p(s'\mid s,a)v^*(s')
\right)
}_{q^*(s,a)}
\end{align*}
$$
> `policy_star = action_star.one_hot()`
