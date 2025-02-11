- **Gap**: policy-based + value-based
  $$\theta_{t+1}=\theta_{t}+\alpha \nabla_\theta \ln \pi(a_t \mid s_t, \theta_t) {\color{Red}  q_t(s_t,a_t)}$$
- Algorithms
  - the simplest actor-critic (QAC)
  - Advantage actor-critic (A2C)
  - Off-policy actor-critic
    - Importance sampling
  - Deterministic actor-critic (DPG)

> [!NOTE] 为什么叫actor-critic
> 其实actor就是policy-based，critic就是value-based，而整个算法其实就是[[09 Policy Gradient Methods]]，为了突出其中value的作用，上面用<font color=red>红色标注</font>，其实整个方法就是[[08 Value Function Methods]]+[[09 Policy Gradient Methods]]
