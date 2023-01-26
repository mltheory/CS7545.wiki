<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 5 - Deviation Bounds</h2>
<h3 align=center> January 24, 2023 </h3>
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
$$P(|X-\mathbb{E}[X]| \geq t\sigma)\leq \frac{1}{t^2} \ \ \forall \ \ t>0$$
Proof: Consider the R.V. $Y=(X-\mathbb{E}[X])^2$, then using Markov's inequality for $Y$, we get:

$$
\begin{align*}
P(Y \geq t^2\mathbb{E}[Y])&\leq \frac{1}{t^2}\\
P((X-\mathbb{E}[X])^2 \geq t^2\mathbb{E}[(X-\mathbb{E}[X])^2)&\leq \frac{1}{t^2}\\
P((X-\mathbb{E}[X])^2 \geq t^2\sigma^2)&\leq \frac{1}{t^2}\\
\Rightarrow P(|X-\mathbb{E}[X]| \geq t\sigma)&\leq \frac{1}{t^2}  & &\text{since terms on both sides are positive we can take square root} \\
\end{align*} 
$$


**Definition 5.1 - $\sigma$-subgaussians R.V.s:** Let $X$ be R.V. with $\mathbb{E}[X]=0$ that satisfies, for all $\lambda$
$$\mathbb{E}[e^{\lambda X}] \leq e^{\lambda^2\sigma^2/2}$$
for some $\sigma>0$ then we say that $X$ is $\sigma$-subgaussians.

**Example:** $X\sim\mathcal{N}(0,1)$ is 1-subgaussians.

**Fact (Hoeffding's Lemma, FML page 369):** For any R.V. $X \in [a,b]$ with $\mathbb{E}[X]=0$ we have:
$$\mathbb{E}[e^{\lambda X}] \leq e^{\lambda^2(b-a)^2/2}$$
i.e., $X$ is $\frac{|b-a|}{2}$-subgaussian.









# Heoffding's Theorem
Let any $X_1, \ldots X_n$ be independent and identically distributed random variables with $\mathbb{E}[X_i] = 0$ and $X_i \in [a_i,b_1]$. Then
$$P \left (\sum_i^n X_i \geq t \right) \leq \exp \left(\frac{-2t^2}{\sum_i^n (a_i - b_i)^2} \right)$$

Proof:- Uses Chernoff Technique

For any $\lambda \geq 0$ we have,

$$P(\sum_i X_i \geq t) = P(\exp(\lambda \sum_i X_i) \geq \exp(\lambda t))$$

$$\leq \frac{\mathbb{E} [\exp(\lamda \sum_i X_i)]}{\exp(\lambda t}}$$

$$= \frac{\mathbb{E} [\Pi_i \exp(\lamda X_i)]}{\exp(\lambda t}}$$

$$= \frac{\Pi_i\mathbb{E} [ \exp(\lamda X_i)]}{\exp(\lambda t}}$$

$$= \frac{\Pi_i \exp \left (\lambda^2(b-a)^2/8 \right )}{\exp(\lambda t}}$$

$$= \exp \left (\frac{\lambda^2}{8}(b-a)^2 - \lambda t\right )$$

$$\leq \exp \left(\frac{-2t^2}{\sum_i^n (a_i - b_i)^2} \right)$$

where the last inequality comes by minimizing the quadratic in $\lambda$ inside the exponent