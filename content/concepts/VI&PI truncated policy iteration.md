# Truncated Policy Iteration

## Compare value iteration and policy iteration

Policy iteration: start from $\pi_0$

- Policy evaluation (PE)
  $$
  v_{\pi_{k}} = r_{\pi_{k}} + \gamma P_{\pi_{k}} v_{\pi_{k}}
  $$
- Policy improvement (PI)
  $$
  \pi_{k+1} = \arg\max_{\pi} (r_{\pi_{k}} + \gamma P_{\pi_{k}} v_{\pi_{k}})
  $$

Value iteration: start from $v_0$

- Policy update (PU)
  $$
  \pi_{k+1} = \arg\max_{\pi} (r_{\pi} + \gamma P_{\pi} v_{k})
  $$
- Value update (VU)
  $$
  v_{k+1} = r_{\pi_{k}} + \gamma P_{\pi_{k}} v_{k}
  $$

PE=policy evaluation, PI=policy improvement, PU=policy update, VU=value update

$$
\begin{align*}
&\text{Policy iteration:}\pi_0\xrightarrow{PE}v_{\pi_0}\xrightarrow{PI}\pi_1\xrightarrow{PE}v_{\pi_1}\xrightarrow{PI}\pi_2\xrightarrow{PE}v_{\pi_2}\xrightarrow{PI}\ldots \\
&\text{Value iteration:}\quad\quad\quad\;\,u_0\xrightarrow{PU}\pi_1^{\prime}\xrightarrow{VU}u_1\xrightarrow{PU}\pi_2^{\prime}\xrightarrow{VU}u_2\xrightarrow{PU}\ldots
\end{align*}
$$

## Algorithm

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\;\text{Truncated Policy Iteration} \\
& \textbf{Input: } \text{Probability models } p(r|s,a) \text{ and } p(s'|s,a), \text{ max iterations } j_{\text{truncate}}. \\
& \textbf{Initialization: } \text{Initial guess } \pi_0. \\
& \textbf{While } v_k \text{ not converged:} \\
& \quad \textbf{Policy Evaluation:} \\
& \quad \quad \textbf{Initialize: } v_{k}^{(0)} \text{ arbitrarily}. \\
& \quad \quad \textbf{For } j = 0 \text{ to } j_{\text{truncate}}-1: \\
& \quad \quad \quad \textbf{For each } s \in \mathcal{S}: \\
& \quad \quad \quad \quad v_{k}^{(j+1)}(s) \gets \sum_{a} \pi_k(a|s) \left[ \sum_{r} p(r|s,a)r + \gamma \sum_{s'} p(s'|s,a)v_{k}^{(j)}(s') \right] \\
& \quad \quad v_{k} \gets v_{k}^{(j_{\text{truncate}})} \quad \text{(Update value function)} \\
& \quad \textbf{Policy Improvement:} \\
& \quad \quad \textbf{For each } s \in \mathcal{S}: \\
& \quad \quad \quad \textbf{For each } a \in \mathcal{A}(s): \\
& \quad \quad \quad \quad q_{k}(s,a) \gets \sum_{r} p(r|s,a)r + \gamma \sum_{s'} p(s'|s,a)v_{k}(s') \quad \text{(Q-computation)} \\
& \quad \quad \quad a_{k}^*(s) \gets \arg\max_{a} q_{k}(s,a) \quad \text{(Greedy selection)} \\
& \quad \quad \quad \pi_{k+1}(a|s) \gets \begin{cases}
1 & \text{if } a = a_{k}^*(s) \\
0 & \text{otherwise}
\end{cases} \quad \text{(Policy update)}
\end{align*}}
$$

## Policy Iteration(PI) vs. Value Iteration(VI) vs. Trucated Policy Iteration(TPI)

$$
\begin{align*}
  v_{\pi_1}^{(0)} &=v_0\\
  \text{value iteration}\leftarrow v_{\pi_1}^{(1)} &= r_{\pi_1}+\gamma P_{\pi_1} v_{\pi_1}^{(0)}\\
  v_{\pi_1}^{(2)} &= r_{\pi_1}+\gamma P_{\pi_1} v_{\pi_1}^{(1)}\\
  \vdots\\
  \text{truncated policy iteration}\leftarrow v_{\pi_1}^{(j)} &= r_{\pi_1}+\gamma P_{\pi_1} v_{\pi_1}^{(j-1)}\\
  \vdots\\
  \text{policy iteration}\leftarrow v_{\pi_1}^{(\infty)} &= r_{\pi_1}+\gamma P_{\pi_1} v_{\pi_1}^{(\infty)}\\
\end{align*}
$$

![[assets/Figure_PI_TPI_VI.png|center|300]]

实际上三个算法的效果为PI>TPI>VI，而且通过TPI，可以很清晰的将价值迭代和策略迭代之间的关系紧密联系起来：

1. PI的`Policy evaluation`部分和VI的`Value update`部分的公式是一样的，都是通过Bellman equation来更新状态价值函数，但是有所区别的是PI中的`Policy evaluation`部分需要迭代至收敛，而VI中的`Policy update`部分只需要一次迭代。
2. 观察TPI中的$j_{\text{truncate}}$，当这个参数为1时（再交换一下`Policy evaluation`和`Policy improvement`的顺序，同时保持pe中的$v_0$继承最新那个v），TPI就退化为VI，当这个参数为$\infty$时，TPI就变成了PI，所以TPI是PI和VI的一个折中方案。
