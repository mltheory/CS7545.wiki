<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Jacob Abernethy, Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 06</h2>
<h3 align=center> January 25, 2024 </h3>
<h4 align=center> Scribes:</h4>

## Homework
In this problem we will study an example of the Bayes classifier in a binary classification setting where $\mathcal{X}=\mathbb{R}$. Let $Y=1$ with probability $1/2$ and $Y=-1$ otherwise. Then, we draw $X$ as follows: if $Y=1$ let $X\sim \mathcal{N}(\mu/2,\sigma^2)$ and if $Y=-1$ let $X\sim \mathcal{N}(-\mu/2,\sigma^2)$ where $\mathcal{N}(\mu,\sigma^2)$ is the Gaussian distribution with mean $\mu$ and variance $\sigma^2$.

1. **Graded.** Recall that $\eta(x)=\Pr[Y=1|X=x]$. Show that
$$\eta(x)=\frac{1}{1+\exp(\frac{-x\mu}{\sigma^2})}.$$
**Hint.** Use Bayes' rule.

2. **Graded.** Compute an analytical expression for $h_{\textnormal{Bayes}}$ (*i.e.*, substitute $\eta(x)$ and simplify the resulting expression).

3. **Graded.** Compute the Bayes error $L(h_{\textnormal{Bayes}})$. You can leave your answer in terms of the Gaussian cdf $\Phi$.

4. **Graded.** On which point(s) $x\in \mathbb{R}$ is $h_{\textnormal{Bayes}}$ most likely to make a mistake? Why?