# Action value

- State value: the average return the agent can get starting from a state
- Action value: the average return the agent can get starting from a state and taking an action

Definition:
$$
q_\pi(s,a) = \mathbb{E}[G_t \mid S_t=s, A_t=a]
$$

- $q_\pi$ is a function of state-action pair $(s,a)$
- the function depends on $\pi$

Recalls that:
$$
\underbrace{
\mathbb{E}[G_t \mid S_t = s]
}_{v_\pi(s)} = \sum_a
\underbrace{
\mathbb{E}[G_t \mid S_t = s, A_t = a]
}_{q_\pi(s,a)} \pi(a\mid s)
$$
Hence,
$$
{\color{red}v_\pi(s)} = \sum_a \pi(a\mid s) {\color{blue}q_\pi(s,a)}
$$
Also we can expand it, refer to [[BE Bellman Equation#^65d540| the derivation of state value]]
$$
{\color{blue}q_\pi(s,a)} = \sum_r p(r\mid s, a) r + \gamma \sum_{s'}  p(s'|s,a) {\color{red}v_\pi(s')}  
$$

## Matrix form

> Less is more, then we will have six matrix formulla here

All in one:
$$
v_\pi = \pi @ (P_r R + \gamma P_s v_\pi)\\
$$
Two sides of the coin:
$$
\begin{align*}
q_\pi &= P_rR+\gamma P_s v_\pi \\
v_\pi &= \pi @ q_\pi
\end{align*}
$$
Three basic formula we got during the derivation of state value:
$$
\begin{align*}
v_\pi & = r_\pi + \gamma P_\pi v_\pi\\
r_\pi & = \pi @ P_r R\\
P_\pi & = \pi @ P_s \\
\end{align*}
$$

> [!hint] 一些有意思的地方
> 最后其实可以发现一个有意思的点就是$q_\pi\in\mathbb{R}^{n\times m}$，也就是说action value和policy的shape是一样的，这也就说明了我们其实说白了是在从action value中通过policy概率去统合每个动作的价值，才得到当前state的价值，这样显得非常直观，但是又非常巧妙的将action probability(policy)和action value一一对应起来了；
> 这也基本解决当时初学强化学习时一直没弄弄懂Q表和policy的关系，当然也可以直接根据action value的大小选取价值最大的action，从而得到当前最正确的policy，这样policy和Q相乘当然也可以得到最大的state value，刚好两全其美。
