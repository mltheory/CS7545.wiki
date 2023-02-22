<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 13</h2>
<h3 align=center> February 21, 2023 </h3>
<h4 align=center> Scribes: Nazal Mohamed, Paul Horton</h4>


# VC Dimension:

Given a set:
```math
S = \left\{(x_i, y_i)\right\}_{i=1}^m \sim D^m
```
```math
x_i \in X
```
```math
y_i \in \{-1,1\}
```
```math
\mathcal H \subseteq \left\{h:X \rightarrow \left\{-1,1 \right\}\right\} $$
```
<u>**Definition**:</u> The restriction of $\mathcal H$ to $S$ $\mathcal H|_s = \{ (h(x_1),...,h(x_m)):h \in \mathcal H\}$


<u>**Definition**:</u> The growth function $\Pi_{\mathcal H}(m) = \max_{S \subseteq X, |S| = m} |\mathcal H|_s|$

The growth function is bounded by $\Pi_{\mathcal H}(m) \leq 2^m$ for a binary function.

<u>**Definition**:</u> A set of $S$ of size $m$ is shattered by $\mathcal H$ if $|\mathcal H|_s| = 2^m$

$$\iff \Pi_{\mathcal H}(m) = 2^m$$

<u>**Definition**:</u> The VC-dimension 
```math 
VC_{dim}(\mathcal H) = \max \left\{m: \Pi_{\mathcal H}(m) = 2^m \right\} 
```
This is the largest set shattered by $\mathcal H$.

*Note:* If the $VC_{dim}(\mathcal H) = d$, Then:
 1. There exists a shattered set of size d.
 1. There does not exist a shattered set of size d+1.

*Remark:* For any finite length hypothesis set $\mathcal H < \infty$:

$$VC_{dim}(\mathcal H) \leq \log_2(|\mathcal H|) $$
![](https://github.com/phorton9/phorton9.github.io/blob/master/images/Finite_Infinite.png)

*VC Dimension Examples:*
 1. Axis-aligned rectangles in $R^2$
![](https://github.com/phorton9/phorton9.github.io/blob/master/images/Rectangles.png)
 1. There does not exist a shattered set of size d+1.