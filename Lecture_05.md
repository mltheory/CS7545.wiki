<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 5 - Deviation Bounds</h2>
<h3 align=center> January 34, 2023 </h3>
<h4 align=center> Scribes: Shaan Ul Haque, Neelkamal Bhuyan</h4>


# Section 1

**Theorem (Markov's Inequality)**: For any non-negative random variable $X$, 
$$P(X \geq t\mathbb{E}[X])\leq \frac{1}{t} \ \ \forall \ \ t>0$$
Proof:

$$
\begin{align*}
\mathbb{E}[X]&=\int_{0}^\infty xf(x)dx\\
&\geq \int_{t\mathbb{E}[X]}^\infty xf(x)dx\\
&\geq t\mathbb{E}[X]\int_{t\mathbb{E}[X]}^\infty f(x)dx = t\mathbb{E}[X]P(X \geq t\mathbb{E}[X])\\
\Rightarrow \frac{1}{t}&\geq P(X \geq t\mathbb{E}[X])
\end{align*} 
$$

**Theorem (Chebyshev's Inequality)**: For any random variable $X$, s.t., $\sigma^2=var(X)<\infty$ 
$$P(|X-\mathbb{E}[X] \geq t\sigma)\leq \frac{1}{t^2} \ \ \forall \ \ t>0$$
Proof:

$$
\begin{align*}
\mathbb{E}[X]&=\int_{0}^\infty xf(x)dx\\
&\geq \int_{t\mathbb{E}[X]}^\infty xf(x)dx\\
&\geq t\mathbb{E}[X]\int_{t\mathbb{E}[X]}^\infty f(x)dx = t\mathbb{E}[X]P(X \geq t\mathbb{E}[X])\\
\Rightarrow \frac{1}{t}&\geq P(X \geq t\mathbb{E}[X])
\end{align*} 
$$


**Examples:**
 1. Here is an example
 1. Or another example
 1. One last example


**Exercise:** Can you prove that $\sqrt{2}$ is irrational?









# Heoffding' Theorem
Let any $X_1, \ldots X_n$ be independent and identically distributed random variables with $\mathbb{E}[X_i] = 0$ and $X_i \in [a_i,b_1]$. Then
$$P \left (\sum_i^n X_i \geq t \right) \leq \exp \left(\frac{-2t^2}{\sum_i^n (a_i - b_i)^2} \right)$$

$$\begin{proof} Uses Chernoff's Technique

For any $\lambda \geq 0$, we have \end{proof}$$