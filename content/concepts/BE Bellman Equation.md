# Bellman Equation

## Derivation

Consider a random trajectory:

$$
S_t \xrightarrow{A_t} R_{t+1},S_{t+1}
\xrightarrow{A_{t+1}} R_{t+2},S_{t+2}
\xrightarrow{A_{t+2}} R_{t+3},\dots
$$

The return $G_t$ can be written as:

$$
\begin{align*}
G_t & = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots, \\
& = R_{t+1} + \gamma (R_{t+2} + \gamma R_{t+3} + \dots), \\
& = R_{t+1} + \gamma G_{t+1}
\end{align*}
$$

Then state value will be:

$$
\begin{align*}
v_\pi(s) &= \mathbb{E}[G_t\mid S_t=s], \\
&= \mathbb{E}[R_{t+1} + \gamma G_{t+1} \mid S_t=s], \\
&=
{\color{blue}
\mathbb{E}[R_{t+1}\mid S_t=s]
} +
\gamma
{\color{red}
\mathbb{E}[G_{t+1}\mid S_t=s]
}
\end{align*}
$$

- the $\color{blue}\mathbb{E}$ is the mean of immediate rewards
- the $\color{red}\mathbb{E}$ is the mean of future rewards

First we calculate the first term $\color{blue}\mathbb{E}$:
$$
\begin{align*}
{\color{blue}
\mathbb{E}[R_{t+1}\mid S_t=s]
}
& = \sum_a
\pi(a\mid s)
{\color{orange}\mathbb{E}[R_{t+1} \mid S_t=s,A_t=a]}, \\
& = \sum_a
\pi(a\mid s)
{\color{orange}\sum_r p(r\mid s, a) r}

\end{align*}
$$

- the $\color{orange}\mathbb{E}$ consider all the reward $r$ it will get when take such action $a$ at state $s$

Then we calculate the second term $\color{red}\mathbb{E}$: ^08601a
$$
\begin{align*}
{\color{red}
\mathbb{E}[G_{t+1}\mid S_t=s]
}
& = \sum_{s'} {\color{green}\mathbb{E}[G_{t+1}\mid S_t=s,S_{t+1}=s']}p(s'|s), \\
& = \sum_{s'} {\color{green}\mathbb{E}[G_{t+1}\mid S_{t+1}=s']}p(s'|s), \\
& = \sum_{s'} v_\pi(s') {\color{orange}p(s'|s)}, \\
& = \sum_{s'} {\color{red}v_\pi(s')} {\color{orange}\sum_a p(s'|s,a) \pi(a\mid s)}, \\
& = \sum_{s'} {\color{orange}\sum_a \pi(a\mid s) p(s'|s,a) }  {\color{red}v_\pi(s')}, \\
& = \sum_{s'} {\color{blue}\sum_a \pi(a\mid s)} p(s'|s,a)   {\color{red}v_\pi(s')}, \\
& = {\color{blue}\sum_a \pi(a\mid s)} \sum_{s'}  p(s'|s,a)   {\color{red}v_\pi(s')}. \\
\end{align*}
$$

- the $\color{green}\mathbb{E}$ consider the markov memoryless property here
- the ${\color{orange}p(s'|s)}$ consider all the case of action here, so it can expand like this
- the ${\color{blue}\sum_a \pi(a\mid s)}$ is inrelevant with $\sum_{s'}$ so we exchange their order here

Therefore we have: ^65d540

$$
\begin{align*}
{\color{purple}v_\pi(s)}
&=
{\color{blue}
\mathbb{E}[R_{t+1}\mid S_t=s]
} +
\gamma
{\color{red}
\mathbb{E}[G_{t+1}\mid S_t=s]
}, \\
&=
{\color{blue}
\sum_a
\pi(a\mid s)
\sum_r p(r\mid s, a) r
} +
\gamma
{\color{red}
\sum_a \pi(a\mid s) \sum_{s'}  p(s'|s,a) v_\pi(s')
}, \\
&=
\sum_a {\color{violet}\pi(a\mid s)} \left[\sum_r p(r\mid s, a) r + \gamma \sum_{s'}  p(s'|s,a) {\color{purple}v_\pi(s')}  \right], \forall s\in \mathcal{S}.
\end{align*}
$$

- ${\color{purple}v_\pi(s)}$ and ${\color{purple}v_\pi(s')}$ are state values to be caculated. Bootstrapping!
- ${\color{violet}\pi(a\mid s)}$ are given policy. Solving this equation is called policy evaluation.
- $p(r\mid s, a) r$ and $p(s'|s,a)$ represent the dynamic model.

> 假设我们不知道这个dynamic model我们也依然可以求出state value，这就是model-free的算法

### Exercise

![[assets/draw/bellman_equation_example1.excalidraw.svg|center|300]]

- write out the Bellman equations for each state
- solve the state values

$$
\begin{align*}
v_\pi(s_1) &= 0.5 {\color{blue}[-1 + \gamma v_\pi(s_2)]} + 0.5{\color{orange}[0 + \gamma v_\pi(s_3)]}\\
v_\pi(s_2) &= 1 + \gamma v_\pi(s_4) \\
v_\pi(s_3) &= 1 + \gamma v_\pi(s_4) \\
v_\pi(s_4) &= 1 + \gamma v_\pi(s_4)
\end{align*}
$$

Solve the above quations from the last to the first:
$$
\begin{align*}
v_\pi(s_4) &= \frac{1}{1-\gamma} \\
v_\pi(s_3) &= \frac{1}{1-\gamma} \\
v_\pi(s_2) &= \frac{1}{1-\gamma} \\
v_\pi(s_1) &= -0.5 + \frac{\gamma}{1-\gamma}\\
\end{align*}
$$

## Matrix-vector form

Recall that:
$$
\begin{align*}
{\color{purple}v_\pi(s)}
&=
\sum_a \pi(a\mid s) \left[\sum_r p(r\mid s, a) r + \gamma \sum_{s'}  p(s'|s,a) v_\pi(s') \right], \\
&=
{\color{blue}
\sum_a
\pi(a\mid s)
\sum_r p(r\mid s, a) r
} +
\gamma
{\color{red}
\sum_a \pi(a\mid s) \sum_{s'}  p(s'|s,a) v_\pi(s')
}, \\
&=
{\color{blue}
r_\pi(s)
}
+
\gamma
{\color{red}
\sum_{s'} p(s'|s) v_\pi(s')
}. \\
\end{align*}
$$

- ${\color{blue}r_\pi(s)}={\color{blue}\mathbb{E}[R_{t+1}\mid S_t=s]}$
- the second <font color=red>term</font> of this formula recalls the third line of [[BE Bellman Equation#^08601a|this derivation]]

> [!NOTE] Bellman Equation拆解成三条式子来记忆
>
> $$
> \begin{align*}{
> \color{purple}v_\pi(s)} & = r_\pi(s)+\gamma\sum_{s'}p(s'|s) {\color{purple}v_\pi(s')} \\
> r_{\pi}(s)&\triangleq\sum_{a}\pi(a|s)\sum_{r}p(r|s,a)r \\
> p_{\pi}(s'|s)&\triangleq\sum_{a}\pi(a|s)p(s'|s,a)
> \end{align*}
> $$

Matrix form:
$$
v_\pi = r_\pi + \gamma P_\pi v_\pi
$$
where

- $v_\pi=[v_\pi(s_1),v_\pi(s_2),\dots,v_\pi(s_n)]^T\in \mathbb{R}^n$
- $r_\pi=[r_\pi(s_1),r_\pi(s_2),\dots,r_\pi(s_n)]^T\in \mathbb{R}^n$
- $P_\pi\in\mathbb{R}^{n\times n}$, where $[P_\pi]_{ij}=p_\pi(s_j\mid s_i)=\sum_a \pi(a\mid s_i) p(s_j \mid s_i, a)$
  - also called state transition matrix

> [!hint] $r_\pi(s)$ 和 $P_\pi$ 的表达式可以写成矩阵形式吗？
> See [[appendix/probability&matrix|Probability&Matrix]].

## Solve the state values

> [!question] Why to solve state value
>
> - Given a policy, finding out the corresponding state value is called $\color{blue}\text{policy evaluation}$. It is fundermental problem in RL. It is the foundation to find better policies.
> - It is important to understand how to solve the Bellman equation.

- The closed-form solution:

$$
v_\pi = (I-\gamma P_\pi)^{-1}r_\pi
$$

- The iterative solution to approx the fix point

$$
v_{k+1} = r_\pi + \gamma P_\pi v_k
$$
> For detail, see [[appendix/fix_point_proof|Proof]].
