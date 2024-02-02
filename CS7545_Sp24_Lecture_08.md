<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 08</h2>
<h3 align=center> February 1, 2024 </h3>
<h4 align=center> Scribes: Nitin Vegesna, Yash Kankariya</h4>

## Terms:
 
Recall $X$ is in input space, $D$ is distribution on $X \times$ \{ -1, 1 \}, $\mathbb{H}$ is Hypothesis Class. 

### No-free-Lunch Theorem  Review

Ensures that $\forall \mathbb{H}$, there is a distribution that is at least upper bound mentioned in previous lecture. 

### Generalization error: $$L(h) = Pr[h(x) \neq y]$$

$$S = {(x_i, y_i)}_i=1^m ~ D^m$$ Remember that S consists of i.i.d variables. 

Empirical error: $$\hat{L}_s(h)= \frac{1}{m} \sum _{i=1}^m \mathbf{1} (h(x_i)\neq y_i)$$

ERM: $$\hat{h} = argmin_{h \in \mathbb{H}} \hat{L}_s(h)$$

$$h^* = argmin_{h \in \mathbb{H}} L(h)$$

$$L(\hat{h}) - L(h) = (L(\hat{h}) - L(h^\*)) + (L(h^\*) - L(h))$$

Estimation error: $(L(\hat{h}) - L(h^\*))$

Approximation error: $(L(h^\*) - L(h))$

Prop: $$L(\hat{h}) - L(h^*) \leq 2 \sup_{h \in \mathbb{h}} \left| L(h) - \hat{L}_s(h) \right|$$

We now want to bound the supremum, which depends on the sample size $m$. Generally, as m gets larger, the deviation of the sample from the true distribution gets smaller. 

### Important: The following are world's apart. 

1. There exists $m$ such that $\forall h \in \mathbb{H}$ with prob $\geq 1 - \delta$, $\left| L(h) - \hat{L}_S(h) \right|$$

2. There exists $m$ such that with prob $\geq 1 - \delta$, $\forall h \in \mathbb{H}$, $\left| L(h) - \hat{L}_S(h) \right|$$

2 is correct. We are dealing with supremum, so we need to make sure that no hypothesis deviates by greater than the bound, since the supremum is only dependent on the hypothesis with the greatest deviation. 

The first statement looks like CLT/Hoeffding's. Second is more sophisticated, and it holds simultaneously (uniformly) over $\mathbb{H}$. This is what we need for ERM learning. 

- $\left| L(h) - \hat{L}_S(h) \right|$ is called "uniform distributions"
- second statement is called "uniform convergence"

## "Uniform Convergence Generalization Bound"

Prop: $$\text{Let } \mathbb{H} \in \{h -> \{-1, 1\}\}, \left| H \right| < \infty$$

Then, for any $\delta > 0$, with prob $\geq 1 - \delta$ over $S \sim D^m$, the following holds for all $h \in \mathbb{H}$. 

$$
L(h) \leq \hat{L}_S(h) + \sqrt{\frac{\log\left| \mathbb{H} \right| + \log\left(\frac{1}{\delta}\right)}{2m}}
$$

Key term: $\sqrt{\log\left| \mathbb{H} \right|/m}$

Big research question: How to deal with infinite sized hypothesis classes. 

### Proof: 

We want to find $\epsilon$ such that $$Pr[\forall h \in H, L(h) - \hat{L}_S(h) \leq epsilon] \geq 1 - \delta$$

Equivalent to $$Pr[\forall h \in H, L(h) - \hat{L}_S(h) \geq epsilon] \leq \delta$$

LHS can be written as: $Pr[\cup_{h \in \mathbb{H}} (L(h) - \hat{L}_S(h) \geq epsilon)]$

$$Pr[\cup x_i] \leq \sum Pr[x_i]$$

$$Pr[\cup_{h \in \mathbb{H}} (L(h) - \hat{L}_S(h) \geq \epsilon)] \leq \sum_h Pr[(L(h) - \hat{L}_S(h) \geq \epsilon)]$$

Recall Hoeffding's $Z_1, ..., Z_m$ are independent random variables in $[a_i, b_i]$, $Pr[\mathbb{E}[\frac{1}{m}\sum x_i] - \frac{1}{m} \sum x_i \geq \epsilon]$





## Homework

In lecture we showed the following one-sided uniform convergence generalization bound: for $\mathcal{H}\subseteq \\{h:\mathcal{X}\to\\{-1,1\\}\\}$ such that $|\mathcal{H}|<\infty$ and any $\delta>0$, with probability at least $1-\delta$ over $S\sim\mathcal{D}^m$, the following holds for all $h\in\mathcal{H}$:
$$L(h)\leq \widehat{L}_S(h)+\sqrt{\frac{\log|\mathcal{H}|+\log 1/\delta}{2m}}.$$

This bound shows that the estimation error of the empirical risk minimizer goes to zero with $1/\sqrt{m}$, which is often called the "slow rate". Interestingly, we did not use any properties of $\mathcal{H}$ besides its size. One may wonder whether there is any advantage to choosing a hypothesis class $\mathcal{H}'$ which is the same size as $\mathcal{H}$ but contains "better" functions. In fact, it turns out that if all the functions in $\mathcal{H}'$ have sufficiently low generalization error, we can achieve a "fast rate" of $1/m$.

In order to prove the fast rate bound, we need a more sophisticated concentration bound than Hoeffding's inequality. Let us state *Bernstein's inequality*: Let $Z_1,\dots,Z_m$ be *i.i.d.* random variables with zero mean such that $|Z_i|\leq C$ and $\textnormal{Var}(Z_i)\leq D$ for all $i$. Then for all $\epsilon>0$,
$$\Pr\left[\frac{1}{m}\sum_{i=1}^m Z_i \geq \epsilon \right] \leq \exp\left(\frac{-(m\epsilon^2)/2}{D+(C\epsilon)/3}\right).$$

1. **Graded.** Let $\mathcal{H}\subseteq \\{h:\mathcal{X}\to\\{-1,1\\}\\}$ such that $|\mathcal{H}|<\infty$. Suppose there exists a function $q:\mathbb{R}\to\mathbb{R}$ such that $L(h)\leq q(m)$ for any $h\in\mathcal{H}$ and $S\subseteq \mathcal{X}$ with $|S|=m.$ Use Bernstein's inequality to prove that for any $\delta>0$, with probability at least $1-\delta$ over $S\sim\mathcal{D}^m$, the following holds for all $h\in\mathcal{H}$:
$$L(h)\leq \widehat{L}_S(h)+\sqrt{\frac{8(\log|\mathcal{H}|+\log 1/\delta)q(m)}{m}}+\frac{4(\log|\mathcal{H}|+\log 1/\delta)}{3m}.$$
**Hint.** First, define the $Z_i$'s and compute $C$ and $D$. Then, the rest will be similar to the proof of our original bound, but with Bernstein instead of Hoeffding. It's OK if you get different constants than are listed here.

2. **Graded.** How should $q(m)$ scale in order to obtain the fast rate? It is sufficient to give an answer like $q(m)=\mathcal{O}(?)$ and explain your reasoning.

3. **Ungraded, optional.** A more general form of Bernstein's inequality holds for a very large class of distributions called *subexponential* distributions. These distributions are roughly characterized by having heavier tails than a Gaussian -- they decay with $e^{-x}$ instead of $e^{-x^2}$ -- and they come up often in machine learning theory. If you would like to learn more, read sections 2.7 and 2.8 of [High-Dimensional Probability](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html).