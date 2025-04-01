# Contraction Mapping Theorem

$\color{blue}\text{Fixed point}$: $x\in X$ is a fixed point of $f: X\rightarrow X$ if

$$
f(x)=x
$$

$\color{blue}\text{Contraction mapping}$ (or contractive function): $f$ is a contraction mapping if
$$
\left \| f(x_1) - f(x_2) \right \| \le \gamma \left \| x_1 - x_2 \right \|
$$
where $\gamma\in(0,1)$, $\left \| \cdot \right \|$is vector norm

![[../assets/draw/contraction_mapping.excalidraw.svg|center|500]]

> 翻译成压缩映射

matrix form example:

- $x=f(x)=Ax$, where $x\in \mathbb{R}^n, A\in\mathbb{R}^{n\times n}$ and $\left\|A\right\|\le\gamma<1$

$$
\left\|Ax_1 - Ax_2\right\| = 
\left\|A (x_1 - x_2)\right\| \le
\left\|A\right\|\left\|x_1 - x_2\right\| \le
\gamma \left\|x_1 - x_2\right\|
$$

- therefore, $f(x)=Ax$ is a contraction mapping

$\color{blue}\text{Contraction Mapping Theorem}$

For any equation that has the form $x=f(x)$, if $f$ is a contraction mapping, then

- Existence: There exists a fixed point $x^*$ satisfying $f(x^*) = x^*$.
- Uniqueness: The fixed point $x$ is unique.
- Algorithm: Consider the iterative process: $x_{k+1} = f(x_k)$ where $k = 0,1,2,\ldots$. Then, $x_k \to x^*$ as $k \to \infty$, the convergence rate is exponentially fast.

> 具体的证明可以看Book-Mathematical-Foundation-of-Reinforcement-Learning Box 3.1
