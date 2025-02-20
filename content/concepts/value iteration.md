- Bellman optimality equation
$$
v=f(v)=\max_\pi(r_\pi+\gamma P_\pi v)
$$
- The [[../appendix/contraction_mapping_theorem|contraction_mapping_theorem]] suggests an iterative algorithm:
$$
v_{k+1} = f(v_k)=\max_\pi (r_\pi + \gamma P_\pi v_k), \quad k=1,2,3\dots
$$
where $v_{0}$ can be arbitrary. This algorithm can be eventually find the optimal state value and an optimal policy.

- This algorithm is called $\color{blue}\text{value iteration}$
- Step 1: **policy update**. Given $v_k$
$$
\pi_{k+1}=\arg \max_\pi(r_\pi + \gamma P_\pi v_k)
$$
- Step 2: **value update**.
$$
v_{k+1} = r_{\pi_{k+1}} + \gamma P_{\pi_{k+1}} v_k
$$

> [!question] $v_k$是state value吗？
> 不，这里的$v_k$是迭代过程中的值，不一定满足bellman equation的，比如$v_0$就是随机的

## Algorithm

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\;\text{Value Iteration} \\
& \textbf{Input: } \text{Probability models } p(r|s,a) \text{ and } p(s'|s,a) \text{ for all } (s,a). \\
& \textbf{Initialization: } \text{Initial guess } v_0. \\
& \textbf{While } \|v_k - v_{k-1}\| > \text{threshold:} \\
& \quad \textbf{For each state } s \in \mathcal{S}: \\
& \quad \quad \textbf{For each action } a \in \mathcal{A}(s): \\
& \quad \quad \quad q_k(s,a) \gets \sum_{r} p(r|s,a)r + \gamma\sum_{s'} p(s'|s,a)v_k(s') \quad \text{(Q-value update)} \\
& \quad \quad a_k^*(s) \gets \arg\max_{a} q_k(s,a) \quad \text{(Maximum action value)} \\
& \quad \quad \pi_{k+1}(a|s) \gets \begin{cases}
1 & \text{if } a = a_k^*(s) \\
0 & \text{otherwise}
\end{cases} \quad \text{(Policy update)} \\
& \quad v_{k+1}(s) \gets \max_{a} q_k(s,a) \quad \text{(Value update)}
\end{align*}}
$$
