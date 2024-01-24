<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 05</h2>
<h3 align=center> January 23, 2024 </h3>
<h4 align=center> Scribes: Stephanie Henderson, Rishit Mohan Ahuja </h4>

## [Pre-recorded lecture on YouTube!](https://youtu.be/4oMdDsGuqC0?si=2K3jNlf20RFY9xZr)

## Basics of Probability

**Definition 5.1** ([Random Variable](https://en.wikipedia.org/wiki/Random_variable))

A random variable \(X\) is a function on some sample space \(\Omega \rightarrow \mathbb{R}\).

## Homework Problem

Often Hoeffding's Inequality is stated in a different way. Make sure to use Hoeffding to prove this version.

Let $X_1, \ldots, X_m$ be $m$ independent random variables sampled from the same distribution $D$, where $D$ has support on $[-1,1]$, and the mean of $D$ is $\mu$. Then for some $\alpha, \beta, \gamma > 0$ we have the following statement: with probability at least $1-\delta$

$$
\left|\frac 1 m \sum\_{i=1}^m X_i - \mu \right| \leq \alpha \sqrt{\frac{\log (\beta /\delta)}{\gamma m}}.
$$

When you solve this problem, make sure to get the best values of $\alpha, \beta, \gamma$!