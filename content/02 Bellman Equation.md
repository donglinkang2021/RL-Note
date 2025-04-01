# 02 Bellman Equation

- One concept: state value

$$
v_\pi(s) = \mathbb{E}[G_t \mid S_t = s]
$$

- One tool: Bellman equation

$$
v_\pi = r_\pi + \gamma P_\pi v_\pi
$$

> [!NOTE] Bellman Equation(贝尔曼公式)用一句话来描述
> 实际上就是描述了所有状态的状态值之间的关系。求解贝尔曼公式进而得到一个策略所对应的状态值的一个过程就叫做policy evaluation。

## Outline

1. [[#Motivating examples]]
2. [[concepts/BE state value|State value]]
3. [[concepts/BE Bellman Equation#Derivation|Derivation]]
4. [[concepts/BE Bellman Equation#Matrix-vector form|Matrix-vector form]]
5. [[concepts/BE Bellman Equation#Solve the state values|Solve the state values]]
6. [[concepts/BE action value|Action value]]
7. [[#Summary]]

## Motivating examples

Calculating return is important to evaluate a policy.
[[concepts/Concept return|Return]] is the (discounted) sum of the rewards obtained along a trajectory

![[assets/draw/bellman_equation_example.excalidraw.svg|center|300]]

Let $v_i=v(s_i)$ denote the return obtained starting from $s_i\;(i=1,2,3,4)$
$$
\begin{align*}
v_1 & = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots \\
v_2 & = r_2 + \gamma r_3 + \gamma^2 r_4 + \dots \\
v_3 & = r_3 + \gamma r_4 + \gamma^2 r_1 + \dots \\
v_4 & = r_4 + \gamma r_1 + \gamma^2 r_2 + \dots \\
\end{align*}
$$
Note that we can write it in this method:
$$
\begin{align*}
v_1 & = r_1 + \gamma (r_2 + \gamma r_3 + \dots) = r_1 + \gamma v_2\\
v_2 & = r_2 + \gamma (r_3 + \gamma r_4 + \dots) = r_2 + \gamma v_3\\
v_3 & = r_3 + \gamma (r_4 + \gamma r_1 + \dots) = r_3 + \gamma v_4\\
v_4 & = r_4 + \gamma (r_1 + \gamma r_2 + \dots) = r_4 + \gamma v_1\\
\end{align*}
$$

- The returns rely on each other. Bootstrapping!

Matrix-vector form:
$$
\underbrace{
\left[\begin{array}{c}
v_1 \\
v_2 \\
v_3 \\
v_4
\end{array}\right]
}_{\mathbf{v}}
=
\left[\begin{array}{c}
r_1 \\
r_2 \\
r_3 \\
r_4
\end{array}\right]
+
\left[\begin{array}{c}
\gamma v_2 \\
\gamma v_3 \\
\gamma v_4 \\
\gamma v_1
\end{array}\right]
=\underbrace{
\left[\begin{array}{c}
r_1 \\
r_2 \\
r_3 \\
r_4
\end{array}\right]
}_{\mathbf{r}}+\gamma\underbrace{
\left[\begin{array}{c}
0 & 1 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 \\
1 & 0 & 0 & 0
\end{array}\right]
}_{\mathbf{P}}\underbrace{
\left[\begin{array}{c}
v_1 \\
v_2 \\
v_3 \\
v_4
\end{array}\right]
}_{\mathbf{v}}
$$
$$
\mathbf{v}=\mathbf{r}+\gamma\mathbf{Pv}
$$

## Summary

- State value: $v_\pi(s) = \mathbb{E}[G_t \mid S_t = s]$
- Action value: $v_\pi(s) = \mathbb{E}[G_t \mid S_t = s, A_t=a]$
- The Bellman equation
  - elementwise form:
    - ${\color{red}v_\pi(s)} = \sum_a \pi(a\mid s) {\color{blue}q_\pi(s,a)}$
    - ${\color{blue}q_\pi(s,a)} = \sum_r p(r\mid s, a) r + \gamma \sum_{s'}  p(s'|s,a) {\color{red}v_\pi(s')}$
  - matrix form:
    - $v_\pi = \pi @ q_\pi$
    - $q_\pi = P_rR+\gamma P_s v_\pi$
  - See [[concepts/BE action value#Matrix form|All in one]]
- Closed-form solution and iterative solution.

## Later

Policy evaluation, widely used later

next-->[[03 Bellman Optimality Equation]]
