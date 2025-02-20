> Proof of Expectation and Variance of Sample Mean

$$
\begin{align*}
\mathbb{E}(\bar{x}) &= \mathbb{E}(X) \\
\mathrm{Var}(\bar{x}) &= \frac{\mathrm{Var}(X)}{N}
\end{align*}
$$

For the first equation (Expectation of the sample mean):

$$
\begin{align*}
\mathbb{E}(\bar{x})
&= \mathbb{E}\left(\frac{1}{N}\sum_{j=1}^{N}x_j\right) \quad &&\text{(Definition of sample mean)} \\
&= \frac{1}{N}\sum_{j=1}^{N}\mathbb{E}(x_j) \quad &&\text{(Linearity of expectation)} \\
&= \frac{1}{N}\sum_{j=1}^{N}\mathbb{E}(X) \quad &&\text{(Identically distributed: } \mathbb{E}(x_j) = \mathbb{E}(X) \text{)} \\
&= \frac{1}{N} \cdot N\mathbb{E}(X) \quad &&\text{(Summing } N \text{ identical terms)} \\
&= \mathbb{E}(X) \quad &&\text{(Simplification)}
\end{align*}
$$

For the second equation (Variance of the sample mean):
$$
\begin{align*}
\mathrm{Var}(\bar{x})
&= \mathrm{Var}\left(\frac{1}{N}\sum_{j=1}^{N}x_j\right) \quad &&\text{(Definition of sample mean)} \\
&= \frac{1}{N^2}\sum_{j=1}^{N}\mathrm{Var}(x_j) \quad &&\text{({\color{blue}Independence} + } {\color{red}\mathrm{Var}(aX) = a^2\mathrm{Var}(X)}\text{)} \\
&= \frac{1}{N^2}\sum_{j=1}^{N}\mathrm{Var}(X) \quad &&\text{(Identically distributed: } \mathrm{Var}(x_j) = \mathrm{Var}(X)\text{)} \\
&= \frac{1}{N^2} \cdot N\mathrm{Var}(X) \quad &&\text{(Summing } N \text{ identical terms)} \\
&= \frac{\mathrm{Var}(X)}{N} \quad &&\text{(Simplification)}
\end{align*}
$$

**Key Notes:**

1. **Expectation Proof:**  
   - The second equality uses the **linearity of expectation** (no independence required).  
   - The third equality relies on the **identical distribution** of $x_j$ (i.e., $\mathbb{E}(x_j) = \mathbb{E}(X)$).  

2. **Variance Proof:**  
   - The second equality requires **independence** to decompose $\mathrm{Var}\left(\sum x_j\right)$ into $\sum \mathrm{Var}(x_j)$.  
   - The third equality uses **identical distribution** (i.e., $\mathrm{Var}(x_j) = \mathrm{Var}(X)$).  

## Optional: Derivation of Variance of Sample Mean

To prove the following equation:

$$
\mathrm{Var}\left(\frac{1}{N}\sum_{j=1}^{N}x_j\right) = \frac{1}{N^2}\sum_{j=1}^{N}\mathrm{Var}(x_j)
$$

We note above that we use $\color{blue}{\text{Independence}}$ and $\color{red}{\mathrm{Var}(aX) = a^2\mathrm{Var}(X)}$, which are explained below:

### 1. Variance of a Sum of Independent Random Variables

- Let $x_1, x_2, \dots, x_N$ be independent random variables.
- The variance of their sum is:
  $$
  \mathrm{Var}\left(\sum_{j=1}^{N}x_j\right) = \sum_{j=1}^{N}\mathrm{Var}(x_j) + \sum_{i \neq j}\mathrm{Cov}(x_i, x_j).
  $$
- Since $x_1, x_2, \dots, x_N$ are independent, $\mathrm{Cov}(x_i, x_j) = 0$ for all $i \neq j$.
- Therefore:
  $$
  \mathrm{Var}\left(\sum_{j=1}^{N}x_j\right) = \sum_{j=1}^{N}\mathrm{Var}(x_j).
  $$

### 2. Variance of a Scaled Random Variable

- Let $a$ be a constant and $X$ be a random variable.
- The variance of $aX$ is:
  $$
  \mathrm{Var}(aX) = \mathbb{E}[(aX - \mathbb{E}[aX])^2].
  $$
- Since $\mathbb{E}[aX] = a\mathbb{E}[X]$, we have:
  $$
  \mathrm{Var}(aX) = \mathbb{E}[(aX - a\mathbb{E}[X])^2] = \mathbb{E}[a^2(X - \mathbb{E}[X])^2] = a^2\mathbb{E}[(X - \mathbb{E}[X])^2] = a^2\mathrm{Var}(X).
  $$

### 3. Final Step-by-Step Derivation

- In our case, the sample mean $\bar{x}$ is defined as:
  $$
  \bar{x} = \frac{1}{N}\sum_{j=1}^{N}x_j.
  $$
- Applying the scaling property ($a = \frac{1}{N}$) and the variance of a sum property (due to independence), we get:
  $$
  \mathrm{Var}(\bar{x}) = \mathrm{Var}\left(\frac{1}{N}\sum_{j=1}^{N}x_j\right) = \left(\frac{1}{N}\right)^2 \mathrm{Var}\left(\sum_{j=1}^{N}x_j\right).
  $$
- Substituting the variance of the sum:
  $$
  \mathrm{Var}(\bar{x}) = \frac{1}{N^2} \sum_{j=1}^{N}\mathrm{Var}(x_j).
  $$
