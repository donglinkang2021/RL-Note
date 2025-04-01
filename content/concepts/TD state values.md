# Temporal-Difference State values

## Introduction

1. 本章要做的事情是在policy evaluation中的计算$v_\pi$
2. policy evaluation<->prediction, policy improvement<->control
3. 之前的方法是model-based的方法，通过不断迭代[[VI&PI policy iteration#Algorithm|pi的第一个方程]]来得到可以评估$v_\pi$，现在的方法则是model-free的方法，但与every-visit MC有所不同，我们不需要一个完整的episode，只需要下一步的state和reward即可开始迭代计算$v_\pi$，这是一种非常优雅的incremental manner

## Algorithm description

### Notations

- given policy $\pi$, the aim is to estimate the state values $\{v_\pi(s)\}_{s\in\mathcal{S}}$
- experience samples: $(s_0, r_1, s_1, \dots, r_{t+1}, s_{t+1}, \dots)$ or $\{(s_t, r_{t+1}, s_{t+1})\}_{t=0}^T$

> [!NOTE] Some notations of $v(s)$
>
> - $v_\pi(s)$: the value of state $s$ under policy $\pi$
> - $v_*(s)$: the value of state $s$ under the optimal policy
> - $v(s)$: the true value of state $s$
> - $v(s_t)$: the estimated value of state $s_t$
> - $v_{\color{red}t}(s_t)$: the estimated value of state $s_t$ at time $\color{red}t$ (or iteration $\color{red}t$) during the learning process

### TD learning algorithm

$$
\begin{align}
    v_{\color{red}t+1}(s_t) &= v_{\color{red}t}(s_t) - \alpha_{\color{red}t}(s_t) \left[  v_{\color{red}t}(s_t) - \left[
        r_{t+1} + \gamma v_{\color{red}t}(s_{t+1})
    \right] \right], \\
    v_{\color{red}t+1}(s_t) &= v_{\color{red}t}(s_t), \quad\forall s \neq s_t,\\
\end{align}
$$

where ${\color{red}t}=0,1,2,...$

At time $\color{red}t$:

- $v_{\color{red}t}$ is the estimated state value of $v_\pi(s_t)$
  - the value of the visited state $s_t$ is updated by the following TD target $r_{t+1} + \gamma v_{\color{red}t}(s_{t+1})$
  - the unvisited states $s \neq s_t$ are not updated
- $\alpha_{\color{red}t}(s_t)$ is the learning rate for state $s_t$

## Algorithm properties

$$
\begin{align}
\underbrace{
    v_{\color{red}t+1}(s_t)
}_{\text{new estimate}}
=
\underbrace{
    v_{\color{red}t}(s_t)
}_{\text{current estimate}}
-
\alpha_{\color{red}t}(s_t)
[\overbrace{
v_{\color{red}t}(s_t)
-
[\underbrace{
    r_{t+1} + \gamma v_{\color{red}t}(s_{t+1})
}_{\text{TD target }\bar{v}_{\color{red}t}}]
}^{\text{TD error }\delta_{\color{red}t}}]
\end{align}
$$

上面式子(3)中我们可以看到

- TD target: $\bar{v}_{\color{red}t} \doteq r_{t+1} + \gamma v_{\color{red}t}(s_{t+1})$
  - compared to MC target: $G_t \doteq r_{t+1} + \gamma G_{t+1}$
- TD error: $\delta_{\color{red}t} \doteq v_{\color{red}t}(s_t) - \bar{v}_{\color{red}t}$
  - compared to MC error: $\delta_t \doteq v_{\color{red}t}(s_t) - G_t$

> $\doteq$的意思是“定义为”，参考Sutton书中符号的定义

### TD target

实际上我们这里的TD learning的目的就是使得随着迭代次数$\color{red}t$的增加，TD error $\delta_{\color{red}t}$逐渐减小，最终收敛到0，即$v_{\color{red}t}(s_t) \to \bar{v}_{\color{red}t}$，所以$\bar{v}_{\color{red}t}$又叫做TD target；

简单证明如下：

$$
\begin{align*}
    v_{\color{red}t+1}(s_t) &= v_{\color{red}t}(s_t) - \alpha_{\color{red}t}(s_t) [v_{\color{red}t}(s_t) - \bar{v}_{\color{red}t}] \\
    \Longrightarrow v_{\color{red}t+1}(s_t) - \bar{v}_{\color{red}t} &= v_{\color{red}t}(s_t) - \bar{v}_{\color{red}t} - \alpha_{\color{red}t}(s_t) [v_{\color{red}t}(s_t) - \bar{v}_{\color{red}t}] \\
    \Longrightarrow v_{\color{red}t+1}(s_t) - \bar{v}_{\color{red}t} &= (1 - \alpha_{\color{red}t}(s_t)) [v_{\color{red}t}(s_t) - \bar{v}_{\color{red}t}] \\
    \Longrightarrow |v_{\color{red}t+1}(s_t) - \bar{v}_{\color{red}t}| &= |1 - \alpha_{\color{red}t}(s_t)| |v_{\color{red}t}(s_t) - \bar{v}_{\color{red}t}| \\
    \Longrightarrow |v_{\color{red}t+1}(s_t) - \bar{v}_{\color{red}t}| &\leq |v_{\color{red}t}(s_t) - \bar{v}_{\color{red}t}| \\
\end{align*}
$$

最后一个小于等于号成立的原因是 $0 < 1 - \alpha_{\color{red}t}(s_t) < 1$，而且从最后一个式子可以看出$\delta_{\color{red}t}$是指数级逐渐减小的，最终收敛到0。

### TD error

$$
\delta_{\color{red}t} =
\underbrace{
    v_{\color{red}t}(s_t)
}_{\text{current estimate}}
-
\underbrace{
    \left[ r_{t+1} + \gamma v_{\color{red}t}(s_{t+1}) \right]
}_{\text{better estimate: }\bar{v}_{\color{red}t}}
$$

- it reflects the difference between two time steps $v_{\color{red}t+1}$ and $v_{{\color{red}t}}$
- it reflects the difference between $v_{{\color{red}t}}$ and $v_\pi$
  $$
  \delta_{\pi, {\color{red}t}} \doteq v_\pi(s_t) - \left[ r_{t+1} + \gamma v_\pi(s_{t+1}) \right]
  $$
  
  We know from Chapter 02 [[BE state value|state value]]
  $$
  \begin{align*}
    v_\pi(s) &= \mathbb{E}_\pi[G_t \mid S_t = s] \\
    &= \mathbb{E}_\pi[R_{t+1} + \gamma G_{t+1} \mid S_t = s] \\
    &= \mathbb{E}_\pi[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s]
  \end{align*}
  $$
  
  So we have
  $$
  \mathbb{E}_\pi[\delta_{\pi, {\color{red}t}}|S_t=s_t] =
  v_\pi(s_t) - \mathbb{E}_\pi[R_{t+1} + \gamma v_\pi(S_{t+1})|S_t=s_t] = 0
  $$
  - if $v_{\color{red}t}=v_\pi$, then $\delta_{\color{red}t}=0$ (we want to achieve this)
  - if $\delta_{\color{red}t}\neq 0$, then $v_{\color{red}t}\neq v_\pi$
- the TD error means information-gap(innovation) obtained from the new experience sample $(s_t, r_{t+1}, s_{t+1})$

### MC error & TD error

这里直接参考了Sutton书里的一个非常直观的数学证明(6.6)：

Note that if the array V does not change during the episode (as it does not in Monte Carlo methods), the Monte Carlo error can be written as a sum of TD errors:

$$
\begin{align*}
\underbrace{G_t-V(S_t)}_{\text{MC error}}
&= \underbrace{R_{t+1} + \gamma G_{t+1}}_{G_t} - V(S_t) +
\underbrace{\gamma V(S_{t+1}) - \gamma V(S_{t+1})}_{0}
\\
&= \underbrace{R_{t+1} + \gamma V(S_{t+1}) - V(S_{t})}_{\text{TD error }\delta_t}
 + \gamma
\underbrace{(G_{t+1} - V(S_{t+1}))}_{\text{next MC error}}
\\
&= \delta_t + \gamma \left(\delta_{t+1} + \gamma (G_{t+2} - V(S_{t+2}))\right)
\\
&= \delta_t + \gamma \delta_{t+1} + \gamma^2 \delta_{t+2}^2 + \cdots + \gamma^{T-t} \underbrace{(G_{T} - V(S_{T}))}_{\text{final MC error=0}} = \sum_{k=t}^T\gamma^{k-t}\delta_k.
\end{align*}
$$

> 注意这里的$\delta_t$跟上面的$\delta_{\color{red}t}$的意思不一样

### Others

- the TD(0) in (3) is also called one-step TD
- only estimate the state value of a given policy $\pi$
  - does not estimate the action values like MC methods(TODO LATER-->[[TD Sarsa#Implementation|Sarsa]])
  - does not search for optimal policies like DP(PI,VI) methods(TODO LATER-->[[TD Qlearning#Version 3|Qlearning]])

## The idea of TD learning

> [!faq] Q: TD algorithm在做什么mathematically
>
> A: Given a policy $\pi$, to solve the Bellman equation use model-free method.
>
> 回顾之前出现过的几种解贝尔曼方程的算法[[BE Bellman Equation#Solve the state values|closed-form solution&iterative solution]]，我们之前用过迭代的方式来逐渐逼近$v_\pi$，TD也是采取迭代的方式来做，只不过和之前有所不同：
>
> 1. 这里的迭代是incremental的，每次只需要一个新的experience sample $(s_t, r_{t+1}, s_{t+1})$，然后就可以更新$v_{\color{red}t}(s_t)$，这样就可以逐渐逼近$v_\pi$
>    - 和MC不同，MC需要一个完整的episode，然后才能get mean expectation，从而更新$v(s)$, MC is non-incremental
> 2. 这里的迭代是model-free的，不需要知道环境的具体模型，只需要知道下一步的state和reward即可
>    - 和DP不同，DP需要知道环境的具体模型，然后才能通过迭代来逼近$v_\pi$，DP is model-based

### Use RM to solve Bellman Equation

By definition of [[BE state value|state value]] of a policy $\pi$:
$$
\begin{align*}
v_\pi(s) &= \mathbb{E}_\pi[G_t \mid S_t = s] \\
& = \mathbb{E}_\pi[R + \gamma G_{t+1} \mid S_t = s], \quad \forall s \in \mathcal{S}
\end{align*}
$$

Where $G$ is the  [[Concept return#Discounted return|discounted return]] of the next state $S'$:
$$
\begin{align*}
    \mathbb{E}_\pi[G_{t+1} \mid S_t = s] &= \sum_a \pi(a|s) \sum_{s'} p(s'|s,a)v_\pi(s') \\
    &= \mathbb{E}[v_\pi(S_{t+1}) \mid S_t = s]
\end{align*}
$$

- for derivation of the first equation, see [[BE Bellman Equation#^08601a|here]]

So we have
$$
v_\pi(s) = \mathbb{E}[R + \gamma v_\pi(S_{t+1}) \mid S_t = s]
$$

- sometimes called the Bellman expectation equation

Solve the Bellman equation by RM:
$$
\begin{align*}
    g(v(s)) &= v(s) - \mathbb{E}[R + \gamma v_\pi(S') \mid s] = 0 \\
    \tilde{g}(v(s)) &= v(s) - [r + \gamma v_\pi(s')] \\
    &=
    \underbrace{
        \left (
            v(s) - \mathbb{E}[R + \gamma v_\pi(S') \mid s]
        \right )
    }_{g(v(s))}
    +
    \underbrace{
        \left (
            \mathbb{E}[R + \gamma v_\pi(S') \mid s] - [r + \gamma v_\pi(s')]
        \right )
    }_{\eta}
\end{align*}
$$

Then we can use the RM to solve $g(v(s))=0$ by the following iterative update:
$$
\begin{align*}
    v_{\color{red}k+1}(s)
    &= v_{\color{red}k}(s) - \alpha_{\color{red}k} \tilde{g}(v_{\color{red}k}(s)) \\
    &= v_{\color{red}k}(s) - \alpha_{\color{red}k} \left(  v_{\color{red}k}(s) - \left[
        r_{\color{red}k} + \gamma v_{\pi}(s_{\color{red}k}')
    \right] \right), \quad k=1,2,3,\dots
\end{align*}
$$

where

- $v_{\color{red}k}(s)$ is the estimated state value of $v_\pi(s)$ at $\color{red}k$th step;
- $r_{\color{red}k}, s_{\color{red}k}'$ samples from $R$ and $S'$ at $\color{red}k$th step;
- $\alpha_{\color{red}k}$ is the learning rate at $\color{red}k$th step.

### Modify RM and we get TD learning algorithm

1. 从上面RM形式我们可以看出如果希望求解出$v_\pi(s)$，即$v_{\color{red}k}(s)\to v_\pi(s)$，就需要获得一系列sample, $\{(s, r_{\color{red}k}, s_{\color{red}k}')\}_{\color{red}k=1}^K$，然后通过迭代的方式来逐渐逼近$v_\pi(s)$，当然这里还要加一个条件$\forall s \in \mathcal{S}$，即需要对所有的state都要有对应的samples才能迭代求解；
2. 很自然的，我们在轻松地与环境多次只进行一步交互，并采集大量的这种sample；但是如果只是一步，为什么我们不交互到结束为止呢？这样我们就可以利用一个完整的episode所有的visit了(就像MC episode by episode一样来更新)，那么我们获得的sample就可以写成这种形式$\{(s_t, r_{t+1}, s_{t+1})\}_{t=1}^{T-1}$
3. 对数据采集做完修改之后，那么我们上面几个变量也可以做几个修改：
    - $v_{\color{red}k}(s) \to v_{\color{red}k}(s_t)$
    - $r_{\color{red}k} \to r_{t+1}$
    - $s_{\color{red}k}' \to s_{t+1}$
4. 再根据[[TD state values#TD error]]，我们可以用$v_{\color{red}k}(s_{t+1})$替换$v_{\pi}(s_{t+1})$
5. 至此我们一步一步用RM来解BE，最后推出了[[TD state values#TD learning algorithm|TD learning algorithm]]
   $$
   \begin{align*}
       v_{\color{red}k+1}(s_t) &= v_{\color{red}k}(s_t) - \alpha_{\color{red}k}(s_t) \left[  v_{\color{red}k}(s_t) - \left[
           r_{t+1} + \gamma v_{\color{red}k}(s_{t+1})
       \right] \right], \\
       v_{\color{red}k+1}(s_t) &= v_{\color{red}k}(s_t), \quad\forall s \neq s_t,\\
   \end{align*}
   $$
   where ${\color{red}k}=0,1,2,...$

### Convergence of TD learning

By the [[TD state values#TD learning algorithm|TD learning algorithm]], $v_{\color{red}t}(s)$ converges w.p.1 to $v_\pi(s)$ for all $s\in\mathcal{S}$ as $\color{red}t\to\infty$ if:

1. $\sum_{\color{red}t}^\infty \alpha_{\color{red}t}(s) = \infty$ for all $s\in\mathcal{S}$
   $$
   \begin{cases}
        \alpha_{\color{red}t}(s) > 0, \quad \text{if } s=s_t, \\
        \alpha_{\color{red}t}(s) = 0, \quad \text{if } s\neq s_t.
   \end{cases}
   \Rightarrow \sum_{\color{red}t}^\infty \alpha_{\color{red}t}(s) = \infty
   $$
   requires every state is visited infinitely(or sufficiently many many times) often
2. $\sum_{\color{red}t}^\infty \alpha_{\color{red}t}^2(s) < \infty$ for all $s\in\mathcal{S}$
   - In practice, we can use a small constant learning rate $\alpha_{\color{red}t}(s)=\alpha$ for all $s\in\mathcal{S}$, though it may not satisfy the above conditions.

## TD learning vs. MC learning

> 这一节其实可以放在学完简单的Sarsa之后再来看

| TD/Sarsa learning                                                                                                                                     | MC learning                                                                                                                                                                                                                           |
| ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Online**: TD learning is online. It can update the state/action values immediately after receiving a reward.                                        | **Offline**: MC learning is offline. It has to wait until an episode has been completely collected.                                                                                                                                   |
| **Continuing tasks**: Since TD learning is online, it can handle both episodic and continuing tasks.                                                  | **Episodic tasks**: Since MC learning is offline, it can only handle episodic tasks that has terminate states.                                                                                                                        |
| **Bootstrapping**: TD bootstraps because the update of a value relies on the previous estimate of this value. Hence, it requires initial guesses.     | **Non-bootstrapping**: MC is not bootstrapping, because it can directly estimate state/action values without any initial guess.                                                                                                       |
| **Low estimation variance**: TD has lower than MC because there are fewer random variables. For instance, Sarsa requires $R_{t+1}, S_{t+1}, A_{t+1}$. | **High estimation variance**: To estimate $q_\pi(s_t, a_t)$, we need samples of $R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots$. Suppose the length of each episode is $L$. There are $\| \mathcal{A} \|^L$ possible episodes. |

> bootstrapping的意思是“自举”，即通过已有的估计值来估计新的值，有点像递归的意思，而non-bootstrapping则是直接用sample来估计值，不依赖于已有的估计值
