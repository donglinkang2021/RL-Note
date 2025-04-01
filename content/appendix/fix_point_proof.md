# Proof of the fixed point equation

Assume you have $v_\pi = r_\pi + \gamma P_\pi v_\pi$, prove the iterative form is apporx to the fix point $v_\pi$:
$$
v_{k+1} = r_\pi + \gamma P_\pi v_k
$$
------
Define the error:
$$
\begin{align*}
\delta_k & = v_k - v_\pi \\
\Rightarrow v_k & = \delta_k + v_\pi \\
\end{align*}
$$
Such that:
$$
\begin{align*}
v_{k+1} & = r_\pi + \gamma P_\pi v_k \\
\Rightarrow\delta_{k+1} + v_\pi &= r_\pi + \gamma P_\pi (\delta_k + v_\pi) \\
\end{align*}
$$
Because we have $v_\pi = r_\pi + \gamma P_\pi v_\pi$, and we know that $\gamma < 1, [P_\pi]_{ij}<1$
$$
\begin{align*}
\delta_{k+1} &= \gamma P_\pi \delta_k \\
\Rightarrow \lim_{k\rightarrow \infty } \delta_{k} &= \gamma^{k} P_\pi^{k} \delta_0 = 0
\end{align*}
$$
Hence we have:
$$
\lim_{k\rightarrow\infty}v_k = \lim_{k\rightarrow\infty} (\delta_k+v_\pi) = v_\pi
$$
