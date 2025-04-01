# Proof of Deterministic Policy Gradient

## Notations

Since the policy is deterministic,

$$
a = \mu(s, \theta) \doteq \mu(s)
$$

- $\mu(s)$ is the deterministic policy function.
- $\theta$ is the parameter of the policy function.
- $\mu$ is a mapping from $\mathcal{S}$ to $\mathcal{A}$.

> [!NOTE] $\mu$ v.s. $\pi$
>
> So far, we use the notation $\pi(a|s)$ to represent the stochastic policy,
>
> - $\pi(a|s)$ is the probability of taking action $a$ in state $s$.
> - input: one state $s$, output: a probability distribution over actions.
>
> and now we use $\mu(s)$ to represent the deterministic policy.
>
> - $\mu(s)$ is just the action taken in state $s$.
> - input: one state $s$, output: one action.

we have

$$
v_\mu(s) = q_\mu(s, a) = q_\mu(s, \mu(s))
$$

> [!NOTE] Action value
>
> Remember the stochastic case: $v_\pi(s) = \mathbb{E}_{A\sim\pi}[q_\pi(s, A)]$, refer to [[../concepts/BE action value|action value]], because the action is sampled from the stochastic policy, and now the policy is deterministic (or one-hot), so the action is fixed. (the $\sum_a$ operation can be removed)

## Theorem of DPG

As we mentioned [[../concepts/AC DPG#Theorem of deterministic policy gradient|before]], in the discounted case where $\gamma\in(0,1)$, the gradient of $J(\theta)$ is

$$
\begin{align*}
    \nabla_\theta J(\theta)
    &= \sum_{s\in\mathcal{S}} \rho_\mu(s) \nabla_\theta \mu(s) (\nabla_a q_\mu(s,a))|_{a=\mu(s)} \\
    &= \mathbb{E}_{S\sim\rho_\mu}\left[
        \nabla_\theta \mu(S) (\nabla_a q_\mu(S,a))|_{a=\mu(S)}
    \right]
\end{align*}
$$

Here $\rho_\mu$ is the state distribution under policy $\mu$.

## Derivation of DPG

$$
\begin{align*}
    \nabla_\theta v_\mu(s) &= \nabla_\theta q_\mu(s, a) = \frac{\mathrm{d} q_\mu(s, a)}{\mathrm{d} \theta} \\
    &= \frac{\mathrm{d} q_\mu(s, a)}{\mathrm{d} s} \frac{\mathrm{d} s}{\mathrm{d} \theta} + \frac{\mathrm{d} q_\mu(s, a)}{\mathrm{d} a} \frac{\mathrm{d} a}{\mathrm{d} \theta} \\
    &= (\nabla_\theta {\color{blue}q_\mu(s, a)})|_{a=\mu(s)} + (\nabla_a q_\mu(s, a))|_{a=\mu(s)} \nabla_\theta \mu(s) \\
    &= ({\color{orangered}\nabla_\theta} {\color{blue}\left(
        r(s, a) + \gamma \sum_{s'\in\mathcal{S}} p(s'|s, a) v_\mu(s')
    \right)})|_{a=\mu(s)} + (\nabla_a q_\mu(s, a))|_{a=\mu(s)} \nabla_\theta \mu(s) \\
    &= \left(
        0 + \gamma \sum_{s'\in\mathcal{S}} p(s'|s, a) {\color{orangered}\nabla_\theta} v_\mu(s')
    \right)|_{a=\mu(s)} + (\nabla_a q_\mu(s, a))|_{a=\mu(s)} \nabla_\theta \mu(s) \\
    &= \gamma \sum_{s'\in\mathcal{S}} p(s'|s, \mu(s)) \nabla_\theta v_\mu(s') + \underbrace{(\nabla_a q_\mu(s, a))|_{a=\mu(s)} \nabla_\theta \mu(s)}_{u(s)} \\
\end{align*}
$$

Turn in to matrix form:

- $n=|\mathcal{S}|$, the size of state space
- $\theta\in \mathbb{R}^k$, $k$ is the dimension of parameter $\theta$
- $\nabla_\theta v_\mu(s)$ is a `(k,1)` vector when $s$ is fixed, then $\nabla_\theta v_\mu$ is a `(n,k)` matrix
- $p(s'|s, \mu(s))$ is a `(n,1)` vector when $s$ is fixed, then $P_\mu$ is a `(n,n)` matrix
- $u(s)$ is a `(k,1)` vector when $s$ is fixed, then $u$ is a `(n,k)` matrix

Then we have:

$$
\begin{align*}
    \nabla_\theta v_\mu &= \gamma P_\mu \nabla_\theta v_\mu + u \\
    \Rightarrow \nabla_\theta v_\mu &= (I_n - \gamma P_\mu)^{-1} u = \left(\sum_{k=0}^{\infty}(\gamma P_\mu)^k\right) u
\end{align*}
$$

## TL;DR

- just denote $\mu$ as a one-hot `(n,m)` vector, same as the shape of $\pi$ before
- $P_\mu = \mu @ P_s \in \mathbb{R}^{n\times n}$, same as the shape of $P_\pi$ before

Then we can directly use the result in the [[policy_gradient_proof#TL;DR|policy gradient proof]]:

$$
\begin{align*}
    \mathrm{d} v_\pi &= (I - {\color{violet}\gamma} P_\pi)^{-1} \mathrm{d} \pi @ q_\pi \\
    &= \left(\sum_{k=0}^{\infty}({\color{violet}\gamma}P_\pi)^k\right) \mathrm{d} \pi @ q_\pi
\end{align*}
$$

Just replace $\pi$ by $\mu$, and divide by the factor $\mathrm{d} \theta$

$$
\begin{align*}
    \nabla_\theta v_\mu &= \frac{\mathrm{d} v_\mu}{\mathrm{d} \theta} = \left(\sum_{k=0}^{\infty}({\color{violet}\gamma}P_\mu)^k\right) \frac{\mathrm{d} \mu @ q_\mu}{\mathrm{d} \theta}
\end{align*}
$$

And we know that actually, when $\mu(s)$ is deterministic and just return one value, our $\mathrm{d} \mu @ q_\mu / \mathrm{d} \theta$ element-wise form is

$$
\begin{align*}
    \frac{\mathrm{d} q(s, \mu(s))}{\mathrm{d} \theta}
    &= \frac{\mathrm{d} q(s, a)}{\mathrm{d} a} |_{a=\mu(s)} \frac{\mathrm{d} a}{\mathrm{d} \theta} \\
    &= (\nabla_a q(s, a))|_{a=\mu(s)} \nabla_\theta \mu(s)
\end{align*}
$$

Then we have the deterministic policy gradient, unified form:

$$
\boxed{\nabla J(\theta) = C \rho \nabla \mu @ q_\mu}
$$

Element-wise form:

$$
\nabla_\theta J(\theta) = C \sum_{s\in\mathcal{S}} \rho_\mu(s) \nabla_\theta \mu(s) (\nabla_a q_\mu(s,a))|_{a=\mu(s)}
$$

- $\rho_\mu$ is the state distribution under policy $\mu$
- $C = 1 / (1 - \gamma)$
 