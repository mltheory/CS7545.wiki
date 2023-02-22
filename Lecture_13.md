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
 1. Axis-aligned rectangles in $R^2$ : Even though you can't shatter the configuration with three in a line, this is not an issue because all you need is to show there exists a configuration of three points that can be shattered. 
![](https://github.com/phorton9/phorton9.github.io/blob/master/images/Rectangles.png)
An axis-aligned rectangle can't shatter any set of 5 points: If you set the maximum (positive and negative) for each axis as a positive with the remaining as a negative can't be shattered.
![image](https://user-images.githubusercontent.com/71134634/220505620-d76c3d24-09e3-4089-bc99-4cc84a8806bb.png)

 2. Halfspace in $R^2$ :
![image](https://user-images.githubusercontent.com/71134634/220504853-aa01964a-3ec8-44ce-baa3-ab4614e0fb3e.png)

**Theorem (Radon's)**: Let X be a set of n+2 points in $R^n$, then X can be particitioned into $x_1 \cup x_2 = x$ such that $conv(x_1) \cap conv(x_2) \neq \emptyset $

![image](https://user-images.githubusercontent.com/71134634/220506639-c8215fc9-4b7f-48d2-a529-4d85f8e23a8d.png)

 3. Halfspace in $R^N$:
Can shatter the set $S = origin \cup  \{e_i\}_{i=1}^n$ where $e_i = (0,0,...,1,...,0)$. Take the origin and each point (0,0,1), (0,1,0), and (1,0,0). No set of size N+2 can be shattered which is proved using Radon's Theorem.

 4. Convex polygon:
```math
\mathcal H = \left\{ \text{all convex polygons in }R^2 \right\} \text{has }VC_{dim} = \infty
```
![image](https://user-images.githubusercontent.com/71134634/220507518-977ae486-a43f-4a79-900f-2ac8ffb2343f.png)

![image](https://user-images.githubusercontent.com/71134634/220507563-3c4a7998-f372-4abc-9a6f-c9bd2b653479.png)

