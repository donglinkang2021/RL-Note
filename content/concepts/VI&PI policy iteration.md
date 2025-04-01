# Policy Iteration

Given a random initial policy $\pi_0$

- Step 1: policy evaluation
  To calculate the state value of $\pi_k$
  $$
  v_{\pi_k}=r_{\pi_k}+\gamma P_{\pi_k} v_{\pi_k}
  $$
  Note that $v_{\pi_k}$ is state value function here.
- Step 2: policy improvement
  $$
  \pi_{k+1} = \arg \max_\pi(r_\pi+\gamma P_\pi v_{\pi_k})
  $$
  The maximation is component-wise.

- Q1: how to calculate the state value of $\pi_k$? embed value iteration to calculate
- Q2: why is $\pi_{k+1}$ better than $\pi_k$? because we get the max $v_{\pi_{k+1}}\ge v_{\pi_{k}}$
- Q3: why such iterative algorithm reach optimal policy? because final the $v_{\pi_{k}}$ converges to $v_*$
- Q4: what is the relationship between policy iteration and value iteration? see [[VI&PI truncated policy iteration|Compare vi and pi]]

## Algorithm

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\;\text{Policy Iteration} \\
& \textbf{Input: } \text{Probability models } p(r|s,a) \text{ and } p(s'|s,a) \text{ for all } (s,a). \\
& \textbf{Initialization: } \text{Initial guess } \pi_0. \\
& \textbf{While } \|v_{\pi_k} - v_{\pi_{k-1}}\| > \text{threshold:} \\
& \quad \textbf{Policy Evaluation:} \\
& \quad \quad \textbf{Initialization: } \text{Arbitrary initial guess } v_{\pi_k}^{(0)}. \\
& \quad \quad \textbf{While } \|v_{\pi_k}^{(j)} - v_{\pi_k}^{(j-1)}\| > \text{threshold:} \\
& \quad \quad \quad \textbf{For each state } s \in \mathcal{S}: \\
& \quad \quad \quad \quad v_{\pi_k}^{(j+1)}(s) \gets \sum_{a} \pi_k(a|s) \left[ \sum_{r} p(r|s,a)r + \gamma \sum_{s'} p(s'|s,a)v_{\pi_k}^{(j)}(s') \right] \\
& \quad \textbf{Policy Improvement:} \\
& \quad \quad \textbf{For each state } s \in \mathcal{S}: \\
& \quad \quad \quad \textbf{For each action } a \in \mathcal{A}: \\
& \quad \quad \quad \quad q_k(s,a) \gets \sum_{r} p(r|s,a)r + \gamma \sum_{s'} p(s'|s,a)v_{\pi_k}(s') \quad \text{(Q-value)} \\
& \quad \quad \quad a_k^*(s) \gets \arg\max_{a} q_k(s,a) \quad \text{(Greedy action)} \\
& \quad \quad \quad \pi_{k+1}(a|s) \gets \begin{cases}
1 & \text{if } a = a_k^*(s) \\
0 & \text{otherwise}
\end{cases} \quad \text{(Policy update)}
\end{align*}}
$$
