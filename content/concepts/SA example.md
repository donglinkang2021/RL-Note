## Review

Remember [[MC example#Law of large numbers|Law of large numbers]], the mean estimation problem:

- consider a random variable $X$
- suppose that we collected a sequence of i.i.d. samples $\{x_j\}_{j=1}^{N}$ from $X$
- aim is to estimate $\mathbb{E}[X]$
- The expectation of $X$ can be approximated by
  $$
  \mathbb{E}[X] \approx \bar{x} = \frac{1}{N}\sum_{j=1}^{N}x_j
  $$
- the basic idea of Monte Carlo estimation
- $\lim_{N\to\infty}\bar{x} = \mathbb{E}[X]$

> [!faq] 重申：为什么这么关注mean estimation？
> 之前已经在[[MC example#Summary|这里]]提过一次，当时是从环境模型的两个概率分布的角度出发（因为我们希望用一些别的什么东西替代环境模型的概率形式，这个东西其实就是$\mathbb{E}$）。其实除了这个角度，我们大部分在强化学习问题中的值比如action values和gradients都是由expectation的形式所定义的。

New question: how to calculate the mean $\bar{x}$?

1. **Non-incremental**: trivial(平常的), **wait** until all samples are collected, then calculate the average
   - drawback: cannot get the estimation during the collecting process
2. **Incremental**: update the average after each sample

## Incremental mean estimation

Suppose $w_{k}$ is the average of the first $k$ samples

$$
w_{k} = \frac{1}{k} \sum_{i=1}^{k}x_i, \quad k=1,2,\ldots
$$

hence

$$
w_{k-1} = \frac{1}{k-1}\sum_{i=1}^{k-1}x_i, \quad k=2,3,\ldots
$$

Then we can express $w_{k}$ in terms of $w_{k-1}$ and $x_k$

$$
\begin{align*}
w_{k} &= \frac{1}{k} \sum_{i=1}^{k}x_i \\
&= \frac{1}{k} \left( x_k + \sum_{i=1}^{k-1}x_i \right) \\
&= \frac{1}{k} \left( x_k + (k-1)w_{k-1} \right) \\
&= w_{k-1} - \frac{1}{k}(w_{k-1} - x_k)
\end{align*}
$$

Verification:

$$
\begin{align*}
w_1 &= x_1 \\
w_2 &= w_1 - \frac{1}{2}(w_1 - x_2) = \frac{1}{2}(x_1 + x_2) \\
w_3 &= w_2 - \frac{1}{3}(w_2 - x_3) = \frac{1}{3}(x_1 + x_2 + x_3) \\
\vdots \\
w_k &= \frac{1}{k}\sum_{i=1}^{k}x_i
\end{align*}
$$

> [!NOTE] 注意
> 这里自己改了一下$w_k$的定义，和原视频所讲有细微差别（等价于赵老师课上的$w_{k+1}$）

Remarks:

$$
\begin{align*}
w_{k} &= w_{k-1} - \frac{1}{k}(w_{k-1} - x_k) \\
&= (1-\frac{1}{k})w_{k-1} + \frac{1}{k}x_k
\end{align*}

$$

- mean estimate can be obtained immediately once a sample is received
- $\lim_{k\to\infty}w_k = \mathbb{E}[X]$

A more general form(also known as exponential moving average, EMA, used to estimate the mean of a time series, e.g., smoothing stock prices):

$$
\begin{align*}
w_{k} &= w_{k-1} - {\color{red}\alpha_k}(w_{k-1}-x_k) \\
&= {\color{red}\alpha_k} x_k + (1-{\color{red}\alpha_k})w_{k-1}
\end{align*}
$$

- where $\frac{1}{k}$ is replaced by $\color{red}\alpha_k$
- if $\{\alpha_k\}$ satisify some mild conditions, then $\lim_{k\to\infty}w_k = \mathbb{E}[X]$
- this algorithm is a special SA algorithm, and also a special [[concepts/Stochastic Gradient Descent|SGD]] algorithm
- in the next lecture, we will see [[07 Temporal-Difference Methods|TD]] have simliar (but more complex) form

> [!NOTE] EMA和SGD的相似性
> 确实非常相似，如果将$(w_{k-1}-x_k)$视作梯度的话，如果是batch的形式，和平时我们torch框架中的反向传播就更像了。
