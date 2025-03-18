# Derivation of optimal baseline

> [!NOTE] Preliminiary
>
> 1. [[trace_of_matrix|Trace of Matrix]]
> 2. here we have $\color{red}\mathbb{E} = \mathbb{E}_{S\sim\mu,A\sim\pi}$

The gradient is $\nabla_\theta J(\theta)=\mathbb{E}(X)$ where

$$
X \doteq (q_\pi(S,A) {\color{blue} - b(S)}) \nabla_\theta \ln \pi(A|S, \theta)
$$

- $X$ is a `(k,1)` vector, same as the gradient $\nabla_\theta \ln \pi(A|S, \theta)$
- note $\nabla_\theta J(\theta)$ or $\theta$ is also a `(k,1)` vector
- Let $\bar{x} \doteq \mathbb{E}(X)$, also a `(k,1)` vector

It is common to use **trace** to measure the total variance of a covariance matrix $\mathrm{var}(X)$, and trace is also a scalar obejective function to be optimized:

$$
\begin{align*}
    \mathrm{tr}\left[\mathrm{var}(X)\right]
    &= \mathrm{tr}\left[
        \mathbb{E}\left[
            (X - \bar{x})(X - \bar{x})^T
        \right]
    \right] \\
    &= \mathrm{tr}\left[
        \mathbb{E}\left[
            \underbrace{XX^T}_{(k,k)} - \underbrace{\bar{x} X^T}_{(k,k)} - \underbrace{X \bar{x}^T}_{(k,k)} + \underbrace{\bar{x}\bar{x}^T}_{(k,k)}
        \right]
    \right] \\
    &= \mathbb{E}\left[
            \underbrace{X^TX}_{(1,1)} - \underbrace{X^T \bar{x}}_{(1,1)} - \underbrace{\bar{x}^T X}_{(1,1)}  + \underbrace{\bar{x}^T\bar{x}}_{(1,1)}
        \right] && (\mathrm{tr}(AB) = \mathrm{tr}(BA))\\
    &= \mathbb{E}\left[X^TX\right] - \bar{x}^T\bar{x}
\end{align*}
$$

Then we have

$$
\begin{align*}
\nabla_b \mathrm{tr}\left[\mathrm{var}(X)\right] &= \nabla_b \left(\mathbb{E}\left[X^TX\right] - \bar{x}^T\bar{x}\right) \\
&= \nabla_b \mathbb{E}\left[X^TX\right] - \underbrace{\nabla_b \bar{x}^T\bar{x}}_{0} \\
&= \nabla_b \mathbb{E}\left[
    \underbrace{(\nabla_\theta \ln \pi)^T}_{(1,k)}
    \underbrace{(\nabla_\theta \ln \pi)}_{(k,1)}
    (q_\pi(S,A) - b(S))^2
\right] \\
&= \nabla_b \mathbb{E}\left[
    \|\nabla_\theta \ln \pi\|^2
    (q_\pi(S,A) - b(S))^2
\right] \\
&= -2 \mathbb{E}\left[
    \|\nabla_\theta \ln \pi\|^2
    (q_\pi(S,A) - b(S))
\right]
\end{align*}
$$

To optimize the variance, we need to set the gradient to zero:

$$
\begin{align*}
    \nabla_b \mathrm{tr}\left[\mathrm{var}(X)\right] &= \mathbb{E}\left[
        \|\nabla_\theta \ln \pi\|^2
        (q_\pi(S,A) - b(S))
    \right] = 0
\end{align*}
$$

To ensure the above equation holds, $b(s)$ for any $s\in\mathcal{S}$ should satisfy:

$$
\mathbb{E}_{A\sim\pi}\left[
    \|\nabla_\theta \ln \pi(A|s, \theta)\|^2
    (q_\pi(s,A) - b(s))
\right] = 0
$$

- note: we just expand the expectation $\mathbb{E}$ to state-wise form

The above equation can be easily solved to obtain the optimal baseline:

$$
\boxed{
    b^*(s) = \frac{\mathbb{E}_{A\sim\pi}\left[q_\pi(s,A) \|\nabla_\theta \ln \pi(A|s, \theta)\|^2\right]}{\mathbb{E}_{A\sim\pi}\left[\|\nabla_\theta \ln \pi(A|s, \theta)\|^2\right]}
}
$$

We can remove the weights $\|\nabla_\theta \ln \pi(A|s, \theta)\|^2$ from the above equation, and obtain the suboptimal baseline in a more concise form:

$$
\boxed{
    b^*(s) = \mathbb{E}_{A\sim\pi}[q_\pi(s,A)] = v_\pi(s)
}
$$

> [!NOTE] 说一些证明过程中的感悟
>
> 这一章的证明其实不难，但是自己依然花了比较多的时间，其原因是自己一开始就把X的shape理解错成了(n,m)的matrix，原因很简单，就是自认为和之前在[[policy_gradient_proof]]中的$\nabla \pi$的思想一样，思路是$\pi$.shape=(n,m)-->$\nabla \pi$.shape=(n,m)-->$\nabla\ln\pi$.shape=(n,m)，但实际上直接这样想是错误的，原因如下：
>
> - 在[[policy_gradient_proof#TL;DR]]的章节中的$\nabla$是基本按$d$的操作的格式去一路写下去的，这也是为什么自己可以这样写：$\nabla v_\pi=\nabla(\pi @ q_\pi)=\nabla\pi @ q_\pi+\pi @ \nabla q_\pi$，这个过程是符合$\pi$.shape=(n,m)-->$\nabla \pi$.shape=(n,m)的，这里的$\nabla \pi=d \pi$，但是[[policy_gradient_proof]]中除了TLDR这里的推导($\nabla \neq \nabla_\theta$)以外，其他所有地方的$\nabla \pi$.shape都是等于$\theta$.shape的（因为最开头明确说明了$\nabla = \nabla_\theta$）
> - 本章节目的是针对参数$\theta$(e.g. `(k,1)` vector)，希望可以找到一条梯度下降的方法，既不改变原本下降的梯度$\nabla_\theta J(\theta)=\mathbb{E}(X)$，也可以使得对于$\theta$而言这条路径梯度的方差$\mathrm{var}$不会太大（上面我们就是用trace将(k,k)的这个协方差矩阵的对角线上的协方差值加起来，正好变成一个scalar，去进而求关于b的梯度，得到b的最优解格式），这里的梯度应该是符合$\theta$.shape=(k,1)-->$\nabla_\theta \pi$.shape=(k,1)
>
> 总结就是说，`X.shape=theta.shape=(k,1)`才是正解，最开头关于X的定义式是element-wise的（即对于每个state每个action而言我们是展开写的式子，这里并不可以一眼就把$q_\pi(S,A)$直接就写成`(n,m)`矩阵$q_\pi$了，这样做下去会把问题复杂化）可以回顾这一节内容--> [[../concepts/PG metric gradient#About the policy gradient|About the policy gradient]]
