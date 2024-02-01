<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h2 align=center> Practice Problems for Exam 1</h2>

**Norm Inequality in Unit Ball:**
For $` x \in \mathbb{R}^N `$ and $` p > 1 `$, show that if $` \|x\|_p = 1 `$, then $` \|x\|_\infty \leq 1 `$. Is the converse true? Justify your answer.

**Equality of Vector Norms:**
Provide an example of a vector $` x \in \mathbb{R}^N `$ such that $` \|x\|_1 = \|x\|_2 = \|x\|_\infty `$. Explain why this equality holds for your example.

**Cauchy-Schwarz Inequality in Probability Distributions:**
Let $` p \in \Delta_N `$ be a probability distribution. Use the Cauchy-Schwarz inequality to prove that:
```math
\left(\sum_{i=1}^N p_i^2\right) \left(\sum_{i=1}^N \frac{1}{p_i^2}\right) \geq N^2
```

**Strong Convexity:**
Show that if a function $f$ is convex and $\lambda > 0$, then the function $`g(x) := f(x) + \frac 1 \lambda \|x\|^2`$ is $\lambda$-strongly convex.

**Fenchel Conjugate of Exponential Function:**
Given a convex function $`f(x) = e^x`$, determine its Fenchel conjugate $`f^*(y)`$.

**Modified Random Walk Probability:**
In a classic random walk, where on each time period you take one step forward or backward with equal probability, it is a well-known fact that after $`n`$ time periods you typically end up about $`\sqrt{n}`$ steps away from where you started. Consider a modified random walk where on each time period $`i`$, you take a step forward or backward with equal probability, and the step size is $`i^{-1/2}`$. Let $`X_i`$ be the random variable representing the step taken at time $`i`$, with $`X_i = i^{-1/2}`$ or $`X_i = -i^{-1/2}`$ with equal probability. Show that after $`n`$ time periods, the probability that the random walk is more than $`10\sqrt{\log n}`$ distance from the start is less than 1 in a million.