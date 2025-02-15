- First algorithms for optimal policies
- Three algorithms:
  - value iteration vi
  - policy iteration pi
  - truncated policy iteration
- Two updates
  - policy update
  - value update
- Need the enviroment model

## Outline

1. [[concepts/value iteration|Value iteration algorithm]]
2. [[concepts/policy iteration|Policy iteration algorithm]]
3. [[concepts/truncated policy iteration|Truncated policy iteration algorithm]]

## Summary

- Value iteration: iterative algorithm solving BOE given an initial value ($v_0$)

$$
v_{k+1} = \max_\pi (r_\pi + \gamma P_\pi v_k) 
\Leftrightarrow
\begin{cases}
\text{Policy update:} &\pi_{k+1} = \arg\max_\pi (r_\pi + \gamma P_\pi v_k) \\
\text{Value update:} &v_{k+1} = r_{\pi_{k+1}} + \gamma P_{\pi_{k+1}} v_k
\end{cases}
$$

- Policy iteration: given an initial policy ($\pi_0$)

$$
\begin{cases}
\text{Policy evaluation:} &v_{\pi_k} = r_{\pi_k} + \gamma P_{\pi_k} v_{\pi_k} \\
\text{Policy improvement:} &\pi_{k+1} = \arg\max_\pi (r_\pi + \gamma P_\pi v_{\pi_k})
\end{cases}
$$

- Truncated policy iteration: a mix of value and policy iteration

## Later

with model to without model--> [[05 Monte Carlo Methods]]
