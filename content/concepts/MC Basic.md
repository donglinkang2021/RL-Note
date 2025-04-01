# Monte-Carlo Basic

## Convert policy iteration to be model-free

[[VI&PI policy iteration#Algorithm|Policy iteration]] has two steps:
$$
\begin{cases}
\text{Policy evaluation:} &v_{\pi_k} = r_{\pi_k} + \gamma P_{\pi_k} v_{\pi_k} \\
\text{Policy improvement:} &\pi_{k+1} = \arg\max_\pi (r_\pi + \gamma P_\pi v_{\pi_k})
\end{cases}
$$

See the elementwise form of the policy improvement step:
$$
\begin{align*}
\pi_{k+1}(s) &= \arg\max_\pi \sum_a \pi(a|s) \left[
\sum_r p(r|s,a) r
+
\gamma \sum_{s'} p(s'|s,a) v_{\pi_k}(s')
\right] \\
&= \arg\max_\pi \sum_a \pi(a|s) {\color{red}q_{\pi_k}(s,a)}, \quad s \in \mathcal{S}
\end{align*}
$$

> [!faq] 为什么我们这里不太关注policy evaluation而是policy improvement
> 我们策略迭代都是围绕策略展开的，希望得到下一个策略之前我们最关心的也就是q的值，而对于policy evaluation，我们在policy iteration中是通过iterative form去解第一条式子得到$v_{\pi_k}$的值从而进行下一步的policy improvement的计算的，本质而言我们最后还是要进行q值的计算，所以不妨在policy evaluation阶段我们就直接进行Q值的采样、平均估计（MC method），这也正是可以避免用到环境模型，而是直接进行蒙特卡洛采样估计。

- expression 1: requires the model
  $$
  {\color{red}q_{\pi_k}(s,a)} = \sum_r p(r|s,a) r + \gamma \sum_{s'} p(s'|s,a) v_{\pi_k}(s')
  $$
- expression 2: model-free
  $$
  {\color{red}q_{\pi_k}(s,a)} = \mathbb{E}[G_t|S_t=s, A_t=a]
  $$
  obtain $q$ based on data (samples of experiences)

> [!hint] MC Basic替代环境模型的core idea
> when model is unavailable, we can use data(samples, experience)

- starting from $(s, a)$, following policy $\pi_k$, generate an [[Concept episode#^679b06|episode]]
- the return of this episode is $g(s,a)$, which is a sample of $G_t$ (suggest that $G_t$ is a random variable)
- suppose we have a set of episodes $\{g^{(i)}(s,a)\}$, then we can estimate $q_{\pi_k}(s,a)$ by averaging the returns
  $$
  q_{\pi_k}(s,a) \approx \frac{1}{N} \sum_{i=1}^{N} g^{(i)}(s,a)
  $$
  where $N$ is the number of episodes

## Algorithm

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{MC Basic (Model-Free Policy Iteration)} \\
& \textbf{Input: } \text{Number of episodes } M \text{ per state-action pair } (s,a) \\
& \textbf{Initialization: } \text{Initial policy } \pi_0. \\
& \textbf{For } k = 0, 1, 2, \ldots: \\
& \quad \textbf{Policy Evaluation:} \\
& \quad \quad \textbf{For each state } s \in \mathcal{S}: \\
& \quad \quad \quad \textbf{For each action } a \in \mathcal{A}(s): \\
& \quad \quad \quad \quad \text{Collect } M \text{ episodes starting from } (s,a) \text{, following } \pi_k \\
& \quad \quad \quad \quad q_k(s,a) \gets \frac{1}{M} \sum_{m=1}^{M} G^{(m)}(s,a) \quad \text{(Average return)} \\
& \quad \textbf{Policy Improvement:} \\
& \quad \quad \textbf{For each state } s \in \mathcal{S}: \\
& \quad \quad \quad a_k^*(s) \gets \arg\max_{a \in \mathcal{A}(s)} q_k(s,a) \quad \text{(Greedy action)} \\
& \quad \quad \quad \pi_{k+1}(a|s) \gets \begin{cases}
1 & \text{if } a = a_k^*(s) \\
0 & \text{otherwise}
\end{cases} \quad \text{(Policy update)}
\end{align*}}
$$

or we can combine the `policy evaluation` and `policy improvement` steps into one:

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{MC Basic (Model-Free Policy Iteration)} \\
& \textbf{Input: } \text{Number of episodes } M \text{ per state-action pair } (s,a) \\
& \textbf{Initialization: } \text{Initial policy } \pi_0. \\
& \textbf{For } k = 0, 1, 2, \ldots: \\
& \quad \textbf{For each state } s \in \mathcal{S}: \\
& \quad \quad \textbf{For each action } a \in \mathcal{A}(s): \\
& \quad \quad \quad \text{Collect } M \text{ episodes starting from } (s,a) \text{, following } \pi_k \\
& \quad \quad \quad q_k(s,a) \gets \frac{1}{M} \sum_{m=1}^{M} G^{(m)}(s,a) \quad \text{(Average return)} \\
& \quad \quad a_k^*(s) \gets \arg\max_{a \in \mathcal{A}(s)} q_k(s,a) \quad \text{(Greedy action)} \\
& \quad \quad \pi_{k+1}(a|s) \gets \begin{cases}
1 & \text{if } a = a_k^*(s) \\
0 & \text{otherwise}
\end{cases} \quad \text{(Policy update)}
\end{align*}}
$$

## Notes

- MC Basic is a varient of policy iteration
- model-free build on model-based policy iteration, neccessary to understand [[VI&PI policy iteration|policy iteration]]
- why MC Basic estimate action valuses instead of state values?
  - state values cannot improve policy directly
  - when models are unavailable, we should directly estimate action values
- policy iteration is convergent --> MC Basic is convergent
- episode should be sufficiently long, not have to be infinitely long

> [!NOTE] 赵老师对大家学习的一个想法
> MC Basic在其它地方看不到，原因就是这是赵老师起的名字，在学习的时候应该把最最核心的想法和其它让它看起来更加复杂的这样一些东西给剥离开来。

## Later

- MC Basic is useful to reveal the core idea, but not practical due to its low efficiency

next-->[[concepts/MC Exploring Starts|Use data more efficiently]]
