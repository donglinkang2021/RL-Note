# Monte-Carlo with epsilon-greedy

## Soft Policy

- deterministic policy: greedy policy(only choose the max q action, other unconsidered action probability is just 0)
- stochastic policy: soft policy(the probability to take any action is positive, sample action from probability)
- with soft policy, sufficiently long episodes can guarantee that all state-action pairs are visited
- then we do not need to have a large number of episodes starting from every state-action pair(remove the exploring starts condition)

## $\varepsilon$-greedy Policy

Greedy policy:

$$
\pi(a|s) \gets \begin{cases}
1, & \text{if } a = \arg\max_{a} q(s, a) \\
0, & \text{otherwise}
\end{cases}
$$

$\varepsilon$-greedy policy:

$$
\pi(a|s) \gets \begin{cases}
1 - \varepsilon +
\frac{\varepsilon}{|\mathcal{A}(s)|}, & \text{if } a = \arg\max_{a} q(s, a) \\
\frac{\varepsilon}{|\mathcal{A}(s)|}, & \text{otherwise}
\end{cases}
$$

where:

- $\varepsilon \in [0, 1]$ is a small positive number
- $\mathcal{A}(s)$ is the set of all possible actions in state $s$
- $|\mathcal{A}(s)|$ is the number of actions in $\mathcal{A}(s)$.

> [!hint] Core Idea
> hard to soft这里的idea很简单，就是从greedy action的概率1中挖了一块$\varepsilon$出来分给所有的action（包括greedy action，q最大的那个action），从而让所有action都有概率被选上。
>
> - $\varepsilon \rightarrow 0$ 很显然就会变得更greedy，更倾向于选择q最大的action
>   - p_greedy -> 1, p_others -> 0
>   - more exploitation less exploration
> - $\varepsilon \rightarrow 1$ 就会变得更random，因为被挖出来分配到所有action的概率越来越平均
>   - p_greedy -> 1/|A|, p_others -> 1/|A|
>   - more exploration less exploitation
>
> 利用和探索其实自己的理解又加深了一点
>
> - $\underbrace{\text{exploitation}}_{\color{blue}\text{greedy}}$就是倾向在已知的最好的action中选择
> - $\underbrace{\text{exploration}}_{\color{blue}\text{random}}$就是倾向在所有的action中随机选择
>
> 上一章所提及到的确保每个$(s,a)$都能被访问到的exploring-starts现在也不需要用了，因为我们自带了exploring的功能，不是100%greedy，而是带了$\varepsilon$的random exploration在里面，所以就确保了只要次数够多（一个step足够多的episode），每个$(s,a)$都能被访问到。

## Algorithm

$$
\boxed{\begin{align*}
& \textbf{Algorithm}\; \text{MC }\varepsilon\text{-Greedy (a variant of MC Exploring Starts)} \\
& \textbf{Initialization: } \text{Initial policy } \pi_0(a|s) \text{, value } q(s,a) \text{ for all } (s,a). \text{Returns}(s,a) \gets 0, \text{Num}(s,a) \gets 0. \\
& \textbf{For each episode, do:} \\
& \quad \text{Select starting } (s_0, a_0) \\
& \quad \text{Generate episode } s_0, a_0, r_1, s_1, \ldots, s_{T-1}, a_{T-1}, r_T \text{ following current policy } \pi. \\
& \quad g \gets 0 \\
& \quad \textbf{For } t = T-1, T-2, \ldots, 0: \\
& \quad \quad g \gets \gamma g + r_{t+1} \\
& \quad \quad \text{Returns}(s_t, a_t) \gets \text{Returns}(s_t, a_t) + g \\
& \quad \quad \text{Num}(s_t, a_t) \gets \text{Num}(s_t, a_t) + 1 \\
& \quad \quad q(s_t, a_t) \gets \frac{\text{Returns}(s_t, a_t)}{\text{Num}(s_t, a_t)} \quad \text{(Policy evaluation)} \\
& \quad \quad \pi(a|s_t) \gets \begin{cases}
1 - \varepsilon +
\frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{if } a = \arg\max_{a} q(s_t, a) \\
\frac{\varepsilon}{|\mathcal{A}(s_t)|}, & \text{otherwise}
\end{cases}
\quad \text{(Policy improvement)}
\end{align*}}
$$

- simple modify of MC Exploring Starts
  1. just remove the line of selecting starting $(s_0, a_0)$ under exploring-starts condition
  2. change the policy improvement formula to $\varepsilon$-greedy policy

## Optimality vs exploration

1. 牺牲了$\varepsilon$的最优性来保证探索率，实际上只要$\varepsilon$足够小还是可以趋近于最优的
2. 也可以用decay的方法，一开始设置一个较大的$\varepsilon$，然后随着episode的增加逐渐减小$\varepsilon$，这样可以在开始的时候更多的探索，然后在后面逐渐趋近于最优
3. 可以唯一确定的是只要$\varepsilon$不为零，那么最终的state value肯定不是最优的，因为总是有一部分action的概率是随机的(总可能进入forbidden的区域获得惩罚)，如果太大state value甚至会变成负数（比如环境中陷阱要多于安全的区域，总是乱走那么就会变成负数）
4. 在$\varepsilon$-greedy学习完之后我们希望直接取greedy的最大值进行决策（也叫optimal $\varepsilon$-greedy），相当于就是不希望再带着随机性去探索，而是希望转成对应的greedy policy，并且这个策略和最优策略是相同的(**consistent**)，赵老师举了一个例子就是当$\varepsilon\ge 0.2$时转换后的策略和最优策略怎么都等价不了了，这个告诉我们如果要用$\varepsilon$-greedy的话$\varepsilon$要尽量小，但是又不能为0，所以这个是一个trade-off的问题
