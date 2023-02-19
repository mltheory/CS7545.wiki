<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 10</h2>
<h3 align=center> February 9, 2023 </h3>
<h4 align=center> Scribes: Matthew Lau, Junghwan Lee</h4>

# Introduction

Why do we care about Rademacher complexity? For one, Rademacher complexity will allow us to study uniform deviation (and bound it!). To recall, for fixed sample $S$, the uniform convergence which we want to minimise is
$$\sup_{h\in \mathcal H} |L(h) - \hat L_S(h)|$$
(note: for ease of computation, we will be ignoring the absolute value $|\cdot |$ for the rest of this lecture.)

Earlier in the class, we have seen Rademacher complexity for finite hypothesis classes, but how do we obtain a bound for an infinite hypothesis class (ie. $|\mathcal H| =\infty$)? In this lecture, we consider a generalised hypothesis class that maps from our feature space to the real values, $\mathcal F \subseteq \\{\mathcal X \mapsto \mathbb R\\}$. For instance, this generalised hypothesis class $\mathcal F$ can be a "loss" class that maps features to loss values.

## Recap

Last time, we analysed hypothesis class $\mathcal H \subseteq \\{\mathcal X \mapsto \\{-1, 1\\}\\}$, where our generalisation error (risk) is defined as $L(h) := \mathbb P_{x, y \sim D} [h(x) \neq y]$ and the empirical error / risk is defined as 
$$\hat L_S(h) := \frac{1}{m} \sum_{i=1}^{m} \mathbb{1} [\\{ h(x_i) \neq y_i \\}]$$ 
for hypothesis $h\in \mathcal H$. To generalise this notion, we analyse our new hypothesis class $\mathcal F \subseteq \\{\mathcal X \mapsto \mathbb R\\}$, where our generalisation error (risk) is defined as $L(f) := \mathbb P_{x, y \sim D} [h(x) \neq y]$ and the empirical error / risk is defined as 
$$\hat L_S(f) := \frac{1}{m} \sum_{i=1}^m \mathbb{1} [\\{h(x_i) \neq y_i \\}]$$ 
for hypothesis $f\in \mathcal F$.

How do we relate uniform convergence to Rademacher complexity? "Symmetrization"

# Symmetrization

**Theorem** Symmetrization 

Suppose $\mathcal{F} \subseteq {X \rightarrow \mathbb{R}}$. Then,

$$\mathbb{E}_{S \sim D^m} \sup_{f \in \mathcal{F}} L(f) - \hat{L_S(f)} \leq 2R(\mathcal{F})$$

where

$$R(y) = \mathbb{E_{S \sim D^m}} \mathbb{E_{\sigma}} \sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} \sigma_{i} f(x_i)$$

If $\mathcal{F} \subseteq {X \rightarrow [0,1]}$, there exists a lower bound within a $- \frac{1}{\sqrt{m}} \cdot \text{factor}$

@ref: https://www.cs.cmu.edu/~ninamf/ML11/lect1117.pdf

*Proof*

We use two key ideas:

1. Ghost Sample

We want to study $L(f) - \hat{L_{S}}(f)$, which is difficult because we do not know the true distribution of data. Replace $L(f)$ by $\hat{L_{S}} = \mathbb{E_{S' \sim D^m}}\hat{L_{S'}}(f)$. $S'$ is called ghost sample.

2. Symmetrization

$$\mathbb{E}_{S, S'} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} (f({x'}_i) - f(x_i))] $$

$$= \mathbb{E}_{S, S', \sigma} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} \sigma (f({x'}_i) - f(x_i))] $$

If $\sigma_i=1$, summand does not change. If $\sigma_i=-1$, $f({x'}_i)-f(x) \rightarrow f(x_i) - f({x'}_i)$, therefore this does not change the value because of expectation over $S,S' \sim D^m$ (sum over all possibilities).

$$S = {x_1, ..., x_m}$$

$$S' = {{x'}_1, ..., {x'}_m}$$

there exists another draw 

$$S' = {x_1, ..., x_m}$$

$$S = {{x'}_1, ..., {x'}_m}$$

$$\mathbb{E}_{S \sim D^m} [\sup_{f \in \mathcal{F}} L(f) - \hat{L}_S (f)] $$ 

where

$$ L(f) = \mathbb{E}_{S' \sim D^m} \hat{L}_{S'} (f)$$

Therefore, 

$$\mathbb{E}_{S \sim D^m} [\sup_{f \in \mathcal{F}} \mathbb{E}_{S' \sim D^m}[\hat{L}_{S'}(f) - \hat{L}_{S}(f)]] $$

$$\leq \mathbb{E}_{S,S' \sim D^m} [\sup_{f \in \mathcal{F}} \hat{L}_{S'}(f) - \hat{L}_{S}(f)]$$

by using the fact (subadditivity) that

$$\sup \sum x_i \leq \sum \sup x_i $$

Then,

$$\mathbb{E}_{S,S' \sim D^m} [\sup_{f \in \mathcal{F}} \hat{L}_{S'}(f) - \hat{L}_{S}(f)]$$

$$= \mathbb{E}_{S,S' \sim D^m} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} (f({x_i}') - f(x_i))] $$

$$= \mathbb{E}_{S,S' \sim D^m, \sigma} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} \sigma_i (f({x_i}') - f(x_i))] $$

$$\leq \mathbb{E}_{S,S',\sigma} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} \sigma_i f({x_i}') + \sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} - \sigma_i f(x_i) ] $$

$$= \mathbb{E}_{S',\sigma} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} \sigma_i f({x_i}')] + \mathbb{E}_{S,\sigma} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} (-\sigma_i) f({x_i}')]$$

Above holds because: $\sigma_i$ and $-\sigma_i$ have the same distribution. $S$ and $S'$ have the same distribution.

# Mapping

In fact, let's consider a more specific case where the function class maps onto the interval $[0,1]$ (which occurs naturally in losses like logistic loss), and we can see that we can obtain more results.

**Theorem 2**. Suppose $\mathcal F \subseteq \\{ \mathcal X \mapsto [0, 1] \\}$. Then, for any $0 < \delta < 1$, with probability $\geq 1-\delta$ over sample $S\sim D^m$, then for all $f\in \mathcal F$, we have that:
1. $L(f) \leq \hat L_S(f) + 2 \mathfrak R (\mathcal F) + \sqrt{\frac{\log \frac{1}{\delta}}{2m}}$
2. $L(f) \leq \hat L_S(f) + 2 \hat{\mathfrak R}_S (\mathcal F) + 3\sqrt{\frac{\log \frac{1}{\delta}}{2m}}$

The results we obtain from this theorem are many. For one, we obtain a bound on the generalisation error in terms of the empirical risk, Rademacher complexity and up to a constant defined by how tight we want our bound to be. Although the first result is theoretically interesting, it is often difficult to obtain the actual quantity in practice, due to the difficulty of calculating the Rademacher complexity. Hence, the second result is practically interesting, because we can calculate the empirical Rademacher complexity. Not only that, but using the empirical Rademacher complexity only changes our bound by up to a constant term!

The proof of this theorem will start at the end of these notes, and will continue next lecture. For now, we are more interested to see how this theorem implies a cute corollary about our previous hypothesis class for classification, $\mathcal H \subseteq \\{\mathcal X \mapsto \\{-1, 1\\}\\}$.

**Corollary**. Suppose $\mathcal H \subseteq \\{ \mathcal X \mapsto \\{-1, 1\\} \\}$. Then, for any $0 < \delta < 1$, with probability $\geq 1-\delta$ over sample $S\sim D^m$, then for all $h\in \mathcal H$, we have that:
1. $L(h) \leq \hat L_S(h) + \mathfrak R (\mathcal H) + \sqrt{\frac{\log \frac{1}{\delta}}{2m}}$
2. $L(h) \leq \hat L_S(h) + \hat{\mathfrak R}_S (\mathcal H) + 3\sqrt{\frac{\log \frac{1}{\delta}}{2m}}$

From the corollary, we can see that we have obtained the result that we wanted at the start of lecture; we have obtained a bound on the generalisation error with Rademacher complexity for a general hypothesis class that does classification, $\mathcal H \subseteq \\{\mathcal X \mapsto \\{-1, 1\\}\\}$. We will not prove this corollary, but the proof idea is the following. Let $\mathcal F = \\{ \mathcal X \mapsto \mathbb{1}\\{h(x)\neq y\\}: h\in \mathcal H\\}$. Then, transforming our range from $\\{0, 1\\}$ to $\\{-1, 1\\}$, we obtain that $\hat {\mathfrak{R}}_S(\mathcal F) =\frac{1}{2}\hat {\mathfrak{R}}_S(\mathcal H)$.

Before we start with the proof of theorem 2, we first need McDiarmid's inequality.

**Theorem 3**. McDiarmid's inequality (aka bounded differences). Suppose $g: X^m \rightarrow \mathbb{R}$ and $\exists C_i$, $1 \leq i \leq m$ s.t. $\forall s, s'$ differing in $i$-th component,

$$|g(s) - g(s')| \leq C_i $$

What does it mean?

Suppose,

$$s = (x_1, x_2, ..., x_i, x_{i+1}, ..., x_m) $$

$$s = (x_1, x_2, ..., {x_i}', x_{i+1}, ..., x_m) $$

If I change one data dimension then there would not be a lot of change in function value.

Then, $\forall \epsilon \geq 0$, 

$$Pr_{S \sim D^m} [|g(s) - \mathbb{E}_{S \sim D^m} g(s)| \geq \epsilon ] \leq 2 \exp{\frac{-2\epsilon^2}{\sum_{i=1}^{m}{C_i}^2}}$$


Now, we will start with the proof of theorem 2:
Let $g(S) := \sup_{f\in \mathcal F} [L(f) - \hat L_S(f)]$. Then,

$$
\begin{align}
g(S') - g(S)
&= \sup_{f\in \mathcal F} [L(f) - \hat L_{S'}(f)] - \sup_{f\in \mathcal F} [L(f) - \hat L_{S}(f)]   \\
&\leq \sup_{f\in \mathcal F} [L(f) - \hat L_{S'}(f) - (L(f) - \hat L_{S}(f))] & \text{by subadditivity} \\
&= \sup_{f\in \mathcal F} [L(f) - \hat L_{S'}(f) - L(f) + \hat L_{S}(f)] \\
&= \sup_{f\in \mathcal F} [\hat L_{S}(f) - \hat L_{S'}(f) ] \\
&= \sup_{f\in \mathcal F} \left [ \frac{f(x_i) - f(x_i')}{m} \right ]  &\text{since $S$ and $S'$ differ only in the $i^{th}$ component}\\
&\leq \frac{1}{m}\\
\end{align}
$$

The proof will be continued in the next lecture.