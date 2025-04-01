# State transition

Taking an action $\color{blue}a_2$, the agent move from one state to another.
$$
s_1 \overset{\color{blue}a_2}\longrightarrow s_2
$$

![[assets/draw/state_transition.excalidraw.svg|center]]

- if we take action $\color{green}a_1$, then $s_1 \overset{\color{green}a_1}\longrightarrow s_1$

For forbidden area, at state $s_5$, if take action $\color{blue}a_2$, maybe 2 case here:

- case 1: accessible but with penalty, $s_5 \overset{\color{blue}a_2}\longrightarrow s_6$
- case 2: inaccessible, $s_5 \overset{\color{blue}a_2}\longrightarrow s_5$

Consider the first case later, which is more general and challenging.

> [!NOTE] We can use ==tabular representation== to describe state transition
> Use class `dict` in python maybe convenient to describe it, but this can only represent **determinisitic** cases.

State transition probability ^9591ea

- Intuition: At state $s_1$, if we choose action $\color{blue}a_2$, the next state is $s_2$
- Math:
  $$
  \begin{align*}
  p(s_2 \mid s_1, a_2) & = 1 \\
  p(s_i \mid s_1, a_2) & = 0, \forall i\neq2
  \end{align*}
  $$
- the case is **determinisitic**, the state transition could be **stochastic**
- also we can use `dict` to describe it in python
