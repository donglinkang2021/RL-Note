## Introduction

- [[TD state values#TD learning algorithm|TD algorithm]] introduced before to estimate state values
- now we intoduce Sarsa to directly estimate action values
- aim is to estimate the action values of a given policy $\pi$

## Algorithm

Suppose we hava some experience $\{(s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1})\}$

We can use the following Sarsa algorithm to estimate the action values of a given policy $\pi$:

$$
\begin{align*}
    q_{\color{red}k+1}(s_t, a_t) &= q_{\color{red}k}(s_t, a_t) - \alpha_{\color{red}k}(s_t, a_t) \left[ q_{\color{red}k}(s_t, a_t) - \left[r_{t+1} + \gamma q_{\color{red}k}(s_{t+1}, a_{t+1})\right]\right], \\
    q_{\color{red}k+1}(s, a) &= q_{\color{red}k}(s, a), \quad \forall (s, a) \neq (s_t, a_t).
\end{align*}
$$

where ${\color{red}k}=0,1,2,\dots$

- $q_{\color{red}k}(s_t, a_t)$ is an estimate of $q_{\pi}(s_t, a_t)$
- $\alpha_{\color{red}k}(s_t, a_t)$ is the learning rate depending on $s_t, a_t$

> [!faq] 一些问题
>
> 1. 为什么这个算法叫做Sarsa？$\color{blue}\text{Sarsa}$ is $\text{{\color{blue}S}tate-{\color{blue}A}ction-{\color{blue}R}eward-{\color{blue}S}tate-{\color{blue}A}ction}$, 因为算法的每一步都要包含$(s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1})$
> 2. Sarsa和之前的TD learning的relationship是什么呢？sarsa用action value来估计，而TD learning用state value来估计，换言之，sarsa 其实是 action-value version of TD learning
> 3. What does Sarsa do mathematically? Sarsa is a stochastic approximation algorithm to solev the following equation(another expression of the Bellman equation in terms of action values):
>     $$
>     q_{\pi}(s, a) = \mathbb{E}_{\pi} \left[ R + \gamma q_{\pi}(S', A') \right|s,a],\quad \forall s, a.
>     $$

## Convergence

By the Sarsa algorithm, $q_{\color{red}t}(s, a)$ converges with probability 1 to the action value $q_{\pi}(s, a)$ as $t \to \infty$ for all $(s, a)$ if $\sum_{t} \alpha_{\color{red}t}(s, a) = \infty$ and $\sum_{t} \alpha_{\color{red}t}^2(s, a) < \infty$ for all $(s, a)$.

> [!NOTE] Remarks
>
> Just say that the action values can be found by Sarsa for a given policy $\pi$ if the learning rates satisfy the conditions.

## Implementation

> 可以对比[[MC epsilon-greedy#Algorithm]]的实现来看这里的改进

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{Policy Search by SARSA(on-policy TD) with } \varepsilon\text{-Greedy} \\
& \textbf{Initialization: } \text{Initial policy } \pi_0(a|s) \text{, value function } q(s,a) \text{ for all } (s,a). \text{ Step size } \alpha \in (0,1]. \\
& \textbf{For each episode, do:} \\
& \quad \text{Initialize state } s_0. \\
& \quad \text{Select action } a_0 \text{ using } \pi_0(s_0). \\
& \quad \textbf{While } s_t \text{ is not the target state, do:} \\
& \quad \quad \text{Execute } a_t \text{, observe } r_{t+1}, s_{t+1}. \\
& \quad \quad \text{Select } a_{t+1} \text{ using } \pi_t(s_{t+1}). \\
& \quad \quad \text{Update } q(s_t, a_t): \\
& \quad \quad \quad q(s_t, a_t) \gets q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma q(s_{t+1}, a_{t+1}) - q(s_t, a_t) \right] \\
& \quad \quad \text{Update policy for } s_t: \\
& \quad \quad \quad \pi_{t+1}(a|s_t) \gets \begin{cases}
1 - \varepsilon + \frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{if } a = \arg\max_{a'} q(s_t, a') \\
\frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{otherwise}
\end{cases} \\
& \quad \quad s_t \gets s_{t+1}, \; a_t \gets a_{t+1} \\
\end{align*}}
$$

## n-step Sarsa

> 非常自然的，受之前的[[Stochastic Gradient Descent#BGD, MBGD and SGD|BGD>MBGD>SGD]](batch size的折中)和[[truncated policy iteration#Policy Iteration(PI) vs. Value Iteration(VI) vs. Trucated Policy Iteration(TPI)|PI>TPI>VI]](policy evaluation iteration的折中)，我们这里也可以对MC(一个完整的episode)和Sarsa(一个episode中的一步)进行折中(需要n-step)

The definition of [[action value]] is

$$
q_\pi(s,a) = \mathbb{E}[G_t \mid S_t=s, A_t=a]
$$

The discounted return $G_t$ can be rewritten in different form as

$$
\begin{align*}
  \text{Sarsa}\leftarrow G_t^{(1)} &= R_{t+1}+\gamma q_\pi(S_{t+1},A_{t+1})\\
  G_t^{(2)} &= R_{t+1}+\gamma R_{t+2} + \gamma^2 q_\pi(S_{t+2},A_{t+2})\\
  \vdots\\
  \text{n-step Sarsa}\leftarrow G_t^{(n)} &= R_{t+1}+\gamma R_{t+2} +\cdots + \gamma^n q_\pi(S_{t+n},A_{t+n})\\
  \vdots\\
  \text{MC}\leftarrow G_t^{(\infty)} &= R_{t+1}+\gamma R_{t+2} + \gamma^2 R_{t+2} +\cdots\\
\end{align*}
$$

> [!NOTE] 注意
> 这里的$G_t=G_t^{(1)}=G_t^{(2)}=G_t^{(n)}=G_t^{(\infty)}$，这里只是写成不同的展开形式，可能还有点疑惑为什么是这样：此时应该注意观察这个$q_\pi$，这个是真实的action value，并不等同于$q_{\color{red}t}$，所以这里的所有$G_t$都是一样的，只不过是前瞻的步数不同。

- Sarsa aims to solve:
  $$
  q_\pi(s,a) = \mathbb{E}[G_t^{(1)} |s,a] = \mathbb{E}[R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) |s,a]
  $$
- MC aims to solve:
  $$
  q_\pi(s,a) = \mathbb{E}[G_t^{(\infty)} |s,a] = \mathbb{E}[R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+2} + \cdots |s,a]
  $$
- n-step Sarsa aims to solve:
  $$
  q_\pi(s,a) = \mathbb{E}[G_t^{(n)} |s,a] = \mathbb{E}[R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^n q_\pi(S_{t+n}, A_{t+n}) |s,a]
  $$
- n-step Sarsa algorithm
  $$
    q_{\color{red}k+1}(s_t, a_t) = q_{\color{red}k}(s_t, a_t) - \alpha_{\color{red}k}(s_t,a_t) \left[q_{\color{red}k}(s_t, a_t) - G_{t}^{(n)}\right]
  $$
  - becomes Sarsa when $n=1$
  - becomes MC when $n=\infty$

> [!NOTE] Remarks
>
> 1. n-step Sarsa needs data $(s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1},\cdots, r_{t+n}, s_{t+n}, a_{t+n})$
> 2. 这里的n-step Sarsa就是在policy evaluation做了一点小小改进
> 3. 再n-th step之前我们都是不能update q value的，必须等他收集完
> 4. if n is large, more like MC(large variance, small bias); if n is small, more like Sarsa(small variance, large bias due to initial guess)
