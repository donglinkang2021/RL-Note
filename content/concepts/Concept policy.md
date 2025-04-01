# Policy

$\color{blue}\text{Policy}$: At state $s$, the probability to choose action $a$ is $\pi(a\mid s)$ ^0c440e

> Policy tells the agent what actions to take at a state.

**Intuitive representation**: the **arrows** demonstrate a policy

![[assets/draw/deterministic_policy.excalidraw.svg|center|500]]

**Math representation**: using conditional probability
Deterministic policy at state $s_1$
$$
\begin{align*}
\pi(a_2 \mid s_1) & = 1 \\
\pi(a_i \mid s_1) & = 0, \forall i\neq2
\end{align*}
$$

- $\sum_{i=1}^5\pi(a_i \mid s_1) =1$

![[assets/draw/stochastic_policy.excalidraw.svg|center|500]]

Stochastic policy at state $s_1$
$$
\begin{align*}
\pi(a_2 \mid s_1) & = \pi(a_3 \mid s_1) = 0.5 \\
\pi(a_i \mid s_1) & = 0, \forall i\neq2,3
\end{align*}
$$

> [!NOTE] 如何在编程中表示policy
> 一般用向量或者矩阵来表示，直观的，我们先有tabular representation, a 9x5 table，所以可以直接用矩阵表示，`policy.shape=(9,5), policy.sum(dim=1)=[1,1,1,...,1]`
