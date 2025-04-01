# Proof of the average reward equation

## Question

Prove the equation for the average reward of a policy $\pi$:

$$
\lim_{n\to\infty} \frac{1}{n} \mathbb{E}[\sum_{t=0}^{n-1} R_{t+1}]
= \sum_{s\in \mathcal{S}} d_\pi(s) r_\pi(s)
= \bar{r}_\pi
$$

## Proof

### Step 1: Equation is valid for any starting state $s_0$

First prove that the equation(mentioned in [[../concepts/PG metric#An important equivalent expression of average reward|PG metric: average reward]]) is valid for any starting state $s_0$

$$
\bar{r}_\pi = \lim_{n\to\infty} \frac{1}{n} \mathbb{E}[\sum_{t=0}^{n-1} R_{t+1} | S_0 = s_0] \\
$$

Proof:

$$
\begin{align*}
&\lim_{n\to\infty} \frac{1}{n} \mathbb{E}[\sum_{t=0}^{n-1} R_{t+1} | S_0 = s_0] \\
= &\lim_{n\to\infty} \frac{1}{n} \sum_{t=0}^{n-1} \mathbb{E}[R_{t+1} | S_0 = s_0] && (\text{Linearity of expectation}) \\
= &\lim_{t\to\infty} \mathbb{E}[R_{t+1} | S_0 = s_0] && (\text{Cesaro mean}) \\
= &\lim_{t\to\infty} \sum_{s\in \mathcal{S}} \mathbb{E}[R_{t+1} | S_t = s, S_0 = s_0] p^{(t)}(s|s_0) \\
= &\lim_{t\to\infty} \sum_{s\in \mathcal{S}} \mathbb{E}[R_{t+1} | S_t = s] p^{(t)}(s|s_0) && (\text{Markov memoryless property}) \\
= &\lim_{t\to\infty} \sum_{s\in \mathcal{S}} r_\pi(s) p^{(t)}(s|s_0) && (\text{Definition of } r_\pi(s)) \\
= &\sum_{s\in \mathcal{S}} r_\pi(s) d_\pi(s) && (\text{Stationary distribution}) \\
= &\bar{r}_\pi
\end{align*}
$$

where $p^{(t)}(s|s_0)$ denotes the probability of transitioning from $s_0$ to $s$ using exactly $t$ steps, and note that:

$$
\lim_{t\to\infty} p^{(t)}(s|s_0) = d_\pi(s)
$$

### Step 2: Equation is valid for any state distribution $d$

Next, consider an arbitrary state distribution $d$. By the law of total expectation, we have

$$
\begin{align*}
&\lim_{n\to\infty} \frac{1}{n} \mathbb{E}[\sum_{t=0}^{n-1} R_{t+1}] \\
= &\lim_{n\to\infty} \frac{1}{n} \sum_{s\in \mathcal{S}} d(s) \mathbb{E}[\sum_{t=0}^{n-1} R_{t+1} | S_0 = s] \\
= &\sum_{s\in \mathcal{S}} d(s) \lim_{n\to\infty} \frac{1}{n} \mathbb{E}[\sum_{t=0}^{n-1} R_{t+1} | S_0 = s] \\
= &\sum_{s\in \mathcal{S}} d(s) \bar{r}_\pi && (\text{From Step 1}) \\
= &\bar{r}_\pi
\end{align*}
$$

The proof is complete.

### Cesaro mean

- Also called the Cesaro summation.
- If $\{a_k\}_{k=1}^\infty$ is a convergent sequence such that $\lim_{k\to\infty} a_k$ exists
- then $\left\{\frac{1}{n} \sum_{k=1}^n a_k\right\}_{n=1}^\infty$ is also a convergent sequence such that
  $$
  \lim_{n\to\infty} \frac{1}{n} \sum_{k=1}^n a_k = \lim_{k\to\infty} a_k
  $$
