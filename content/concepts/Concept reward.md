# Reward

$\color{blue}\text{Reward}$ is one of the most unique concepts of RL

- a real number after taking an action
- a positive reward represents encouragement
- a negative reward represents punishment

> [!question] A zero reward? & Positive reward mean punishment?
> a1. Zero reward(No punishment) means encouragement in some degree.
> a2. 没有明确的界定说奖励就必须为正才表示鼓励，只是数学上的trick，如果正数代表惩罚，agent就要去minimize，如果正数代表鼓励，agent就要maximize.

![[assets/draw/reward_design.excalidraw.svg|center]]

> [!NOTE] Reward, interpreted as a **human-machine interface**
> 奖励对于现在的大模型更加重要了，deepseek-r1的grpo就是强化学习对齐llm和人类希望llm能达到的能力的一个很好的例子。

Reward probability ^cf5875

- Intuition: At state $s_1$, take action $\color{green}a_1$, the reward is -1
- Math:
  $$
  \begin{align*}
  p(r=-1 \mid s_1, a_1) & = 1 \\
  p(r\neq-1 \mid s_1, a_1) & = 0
  \end{align*}
  $$
- remarks:
  - here is a deterministic case, reward transition could be stochastic
  - study hard --> get rewards, the quantity of reward is uncertain
  - reward depends on state and action, not the next state
    - $s_1, \color{green}a_1$, get -1 reward
    - $s_1, a_5$, get 0 reward
