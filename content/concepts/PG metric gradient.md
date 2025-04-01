# Gradient of the PG metric

## Introduction

> [!NOTE] 预告
>
> 这节将是笔者认为这个笔记最精彩的一节，会有很多证明，放心食用👀

- Given a metric, we next derive its gradient and then, apply gradient-based methods to optimize the metric.

Simply put, the unified gradient of the metric is given by

$$
\nabla_\theta J(\theta) \propto \sum_s \mu(s) \sum_a q_\pi(s, a) \nabla_\theta \pi(a|s, \theta)
$$

> [!TIP] 重要
>
> 赵老师PPT没有阐述的很清楚这个公式的推导，自己花了差不多一天时间来写的证明，用了matrix form的形式来证的，结合了很多Sutton书中的内容--> [[appendix/policy_gradient_proof]]

## Turn into Expectation

$$
\begin{align*}
    \nabla_\theta J(\theta) &\propto \sum_s \mu(s) \sum_a q_\pi(s, a) \nabla_\theta \pi(a|s, \theta) \\
    &= \mathbb{E}_{S_t\sim\mu} \left[\sum_a q_\pi(S_t, a) \nabla_\theta \pi(a|S_t, \theta)\right]
    && (\text{replace s by the sample $S_t\sim\mu$})\\
    &= \mathbb{E}_{S_t\sim\mu} \left[\sum_a \pi(a|S_t, \theta) q_\pi(S_t, a) \frac{\nabla_\theta \pi(a|S_t, \theta)}{\pi(a|S_t, \theta)}\right]\\
    &= \mathbb{E}_{S_t\sim\mu,A_t\sim\pi} \left[q_\pi(S_t, A_t) \frac{\nabla_\theta \pi(A_t|S_t, \theta)}{\pi(A_t|S_t, \theta)}\right]
    && (\text{replace a by the sample $A_t\sim\pi$})\\
    &= \mathbb{E}_{S_t\sim\mu,A_t\sim\pi} \left[G_t \frac{\nabla_\theta \pi(A_t|S_t, \theta)}{\pi(A_t|S_t, \theta)}\right]
    && (q_\pi(S_t, A_t)\doteq\mathbb{E}\left[G_t|S_t,A_t\right])\\
    &= \mathbb{E}_{S_t\sim\mu,A_t\sim\pi} \left[G_t \nabla_\theta \ln\pi(A_t|S_t, \theta)\right]
\end{align*}
$$

> [!NOTE] 注意上面是如何把一个$\sum_a$和$\sum_s$逐渐提出来变成$\mathbb{E}$的
>
> 1. 我们首先提出来的是$\sum_s \mu(s)$，为了清晰表示，这里在外面的$\mathbb{E}$加上了下标$S\sim\mu$说明是对哪个random variable做期望的，同时将所有小写s替换成大写S，也说明了S此时的分布(on-policy distribution)
> 2. 第二步提出来之前我们先凑出action probability，所以就又能把$\sum_a \pi(a|S, \theta)$提出来，同时在外面的$\mathbb{E}$加上下标$A\sim\pi$，同时将所有小写a替换成大写A
> 3. 为什么要这样提出来变成一个期望形式？因为我们最终还是希望可以通过MC的方法去轻松采样到大量state-action pair的数据的，提出来之后我们就可以像之前一样update by samples

## About the policy gradient

$$
\begin{align*}
    \pi(a|s, \theta) &= \frac{e^{h(s, a, \theta)}}{\sum_{a'} e^{h(s, a', \theta)}} \\
    h(s, a, \theta) &= \theta^T \phi(s, a)
\end{align*}
$$

where

- $\phi(s, a)\in \mathbb{R}^d$ is the [[../appendix/poly_vs_fourier_basis|feature vector]] of state-action pair $(s, a)$
- $\theta\in \mathbb{R}^d$ is the parameter vector of the policy

$$
\begin{align*}
    \nabla_\theta \ln \pi(a|s, \theta) &= \nabla_\theta \ln \frac{e^{h(s, a, \theta)}}{\sum_{a'} e^{h(s, a', \theta)}} \\
    &= \nabla_\theta \left(h(s, a, \theta) - \ln \sum_{a'} e^{h(s, a', \theta)}\right) \\
    &= \nabla_\theta h(s, a, \theta) - \nabla_\theta \ln \sum_{\color{red}a'} e^{h(s, {\color{red}a'}, \theta)} \\
    &= \phi(s, a) - \frac{1}{\sum_{{\color{blue}a''}} e^{h(s, {\color{blue}a''}, \theta)}} \nabla_\theta \sum_{a'} e^{h(s, a', \theta)} \\
    &= \phi(s, a) - \frac{1}{\sum_{{\color{blue}a''}} e^{h(s, {\color{blue}a''}, \theta)}} \sum_{{\color{red}a'}} e^{h(s, {\color{red}a'}, \theta)} \nabla_\theta h(s, {\color{red}a'}, \theta)\\
    &= \phi(s, a) - \sum_{\color{red}a'} \frac{e^{h(s, {\color{red}a'}, \theta)}}{\sum_{\color{blue}a''} e^{h(s, {\color{blue}a''}, \theta)}} \phi(s, {\color{red}a'}) \\
    &= \phi(s, a) - \sum_{a'} \pi(a'|s, \theta) \phi(s, a')
\end{align*}
$$

Remarks:

- such a form based on the softmax function can be realized by a neural network
  - input is $s$, (continuous)
  - output is $a$, (discrete, $|\mathcal{A}|$ outputs)
  - the activation of the output layer is the `softmax` function
- $\pi(a|s, \theta) \in [0, 1]$ for all $a\in\mathcal{A}$ and $\sum_a \pi(a|s, \theta) = 1$
  - the parameterized policy is **stochastic** and hence **exploratory**

> [!NOTE] 一些矩阵想法
>
> 按照之前的做法，我们这里看到也是可以写成矩阵形式的，由上面定义，我们知道
>
> - $\phi$ is a `(n,m,k)` tensor
> - $\theta$ is a `(k,1)` vector
> - $\pi=\mathrm{softmax}(\phi \times \theta, \dim=1)$ is a `(n,m)` matrix
>
> 我们可以直接写成下面这样子：
>
> $$
> \underbrace{\nabla_\theta\ln \pi}_{(n,m,k)} = \underbrace{\phi}_{(n,m,k)} - \underbrace{\pi}_{(n,1,m)} @ \underbrace{\phi}_{(n,m,k)}
> $$
>
> 但是我们的$\nabla_\theta\ln \pi$的shape应该是`(k,1)`的，容易看出：在前向传播过程中，我们的$\theta$是和$\phi$ `(n,m,k)`中的每一个`(1,k)`都做了向量dot-product-sum的操作（这里的广播操作），所以在反向传播过程中，就应该对我们最后得到的一个梯度`(n,m,k)`取`mean(dim=0,dim=1)`，这样就得到了一个`(k,)`的梯度；或者可以直接将上面的矩阵形式reshape成`(k,n*m)`的形式，然后再取`mean(dim=1)`即可;
>
> TL;DR: 前向传播中的广播操作使得$\theta$复制了nxm份，所以在反向传播中，我们需要对nxm份的梯度取平均
