- **Gap**: how to do model-free learning
- Mean estimation with sampling data

$$
\mathbb{E}(X) \approx \bar{x} = \frac{1}{n} \sum_{i=1}^n x_i
$$

- First model-free RL algorithms
- Algorithms
  - MC Basic (policy iteration replace model-based by data-based)
  - MC Exploring Starts
  - MC $\epsilon$-greedy

> [!NOTE] 数据与模型
> 要么有数据没有模型，要么有模型没有数据，这里的模型还是指environment model，我们从始至终都是需要从环境中获得数据的，即使没有环境模型的情况下我们也需要从环境中==采样==数据，然后用期望值来估计，这就是Monte Carlo的思想。

## Outline

1. [[concepts/MC example|Motivating example]]
2. MC Basic
3. MC Exploring Starts
4. MC $\epsilon$-Greedy

## Later

non-incremental to incremental --> [[07 Temporal-Difference Methods]]
