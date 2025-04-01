# 09 Policy Gradient Methods

- **Gap**: from value-based to policy-based
- Contents:
  1. Metrics to define optimal policies:
      $$
      J(\theta)=\bar{v}_\pi,\bar{r}_\pi
      $$
  2. Policy gradient:
      $$
      \nabla J(\theta)=\mathbb{E}[q_\pi(S,A) \nabla_\theta \ln \pi(A \mid S, \theta)]
      $$
  3. Gradient-ascent algorithm(REINFORCE)
      $$
      \theta_{t+1}=\theta_{t}+\alpha q_\pi(s_t,a_t)\nabla_\theta \ln \pi(a_t \mid s_t, \theta_t)
      $$

> [!NOTE] 小思考
> 和前面一章[[08 Value Function Methods]]做出的改进其实是异曲同工的，我们在之前是专注于如何得出value function，从而给它加了一个参数w，通过优化$J(w)$来逼近真实的价值函数，现在我们也是加了一个参数$\theta$希望通过优化$J(\theta)$

## Outline

1. [[concepts/PG idea|Basic idea of policy gradient]]
2. [[concepts/PG metric|Metrics to define optimal policies]]
3. [[concepts/PG metric gradient|Gradients of the metrics]]
4. [[concepts/PG REINFORCE|Gradient ascent algorithm]]
5. [[#Summary]]

## Summary

- Metrics for optimality
- Gradients of the metrics
- Gradient ascent algorithm
  - REINFORCE

## Later

policy-based plus value-based --> [[10 Actor-Critic Methods]]
