# 10 Actor-Critic Methods

- **Gap**: policy-based + value-based
  $$
  \theta_{t+1}=\theta_{t}+\alpha {\color{Red}  q_t(s_t,a_t)}\nabla_\theta \ln \pi(a_t \mid s_t, \theta_t)
  $$
- Algorithms
  - the simplest actor-critic (QAC)
  - Advantage actor-critic (A2C)
  - Off-policy actor-critic
    - Importance sampling
  - Deterministic actor-critic (DPG)

> [!NOTE] 为什么叫actor-critic
> 其实actor就是policy-based，critic就是value-based，而整个算法其实就是[[09 Policy Gradient Methods]]，为了突出其中value的作用，上面用<font color=red>红色标注</font>，其实整个方法就是[[08 Value Function Methods]]+[[09 Policy Gradient Methods]]

## Introduction

Actor-critic methods are still policy gradient methods.

- emphasize(着重于) the structure that incorporates the policy gradient and value-based methods
What are "actor" and "critic"?
- "actor" refers to policy update
- "critic" refers to policy evaluation(or value estimation)

## Outline

1. [[concepts/AC QAC|The simplest actor-critic]]
2. [[concepts/AC A2C|Advantage actor-critic]]
3. [[concepts/AC off-policy|Off-policy actor-critic]]
4. [[concepts/AC DPG|Deterministic actor-critic]]

## Later

next --> your unique journey in the RL field
