# Optimal policy

The state value could be used to evaluate if a policy is good or not: if
$$
v_{\pi_1}(s) \ge v_{\pi_2}(s) \quad \forall s\in \mathcal{S}
$$
then $\pi_1$ is better than $\pi_2$

> [!NOTE] Definition
> $\color{blue}\text{Optimal policy}$: A policy $\pi^*$ is optimal if $v_{\pi^*}(s) \ge v_{\pi}(s)$ for all $s$ and for any other policy $\pi$

questions:

- optimal policy exists?
- optimal policy unique?
- policy stochastic or deterministic?
- how to obtain optimal policy?
to solve this, see next-->[[BOE Bellman Optimality Equation]]
