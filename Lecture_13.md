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

![image](https://user-images.githubusercontent.com/71134634/220650251-d0bad822-681f-4a2c-857b-b878b04dadf8.png)

### *VC Dimension Examples:*
 1. Axis-aligned rectangles in $R^2$ : Points within the rectangle are labeled $+$ while points outside are $-$. Even though you can't shatter the configuration with three in a line, this is not an issue because all you need is to show there exists a configuration of three points that can be shattered. Configuring the four points into the shape of a diamond allows all configurations.

![](https://github.com/phorton9/phorton9.github.io/blob/master/images/Rectangles.png)

An axis-aligned rectangle can't shatter any set of 5 points. If you set the maximum (positive and negative) for each axis as a positive with the remaining as a negative can't be shattered.

![image](https://user-images.githubusercontent.com/71134634/220647647-b089c004-bb03-4c28-b88b-f4bc5e784877.png)


 2. Halfspace in $R^2$ :
Points on one side of the line is labeled $+$ while points on the other side are labeled as $-$. No set of four points can be shattered by a halfspace so the $VC_{dim} = 3$. If you set the points onto the edge of a circle, there is no halfspace that can shatter.

![image](https://user-images.githubusercontent.com/71134634/220652886-f05d51f1-30f3-43d7-be06-d0dd80e43bc8.png)

**Theorem** (_Radon's_): Any set $X$ of $n+2$ points in $R^n$ can be partitioned into two subsets $X_1$ and $X_2$ such that $Conv(X_1) \cap Conv(X_2) \neq \emptyset$.

![image](https://user-images.githubusercontent.com/71134634/220506639-c8215fc9-4b7f-48d2-a529-4d85f8e23a8d.png)

 3. Halfspace in $R^N$:
Can shatter the set $S = origin \cup  \{e_i\}_{i=1}^n$ where $e_i = (0,0,...,1,...,0)$. Take the origin and each point (0,0,1), (0,1,0), and (1,0,0). No set of size N+2 can be shattered which is proved using Radon's Theorem.

 4. Convex polygon:
```math
\mathcal H = \left\{ \text{all convex polygons in }R^2 \right\} \text{has }VC_{dim} = \infty
```
![image](https://user-images.githubusercontent.com/71134634/220649944-0fc05e36-47e7-4510-bea4-e0a5087b3a92.png)


![image](https://user-images.githubusercontent.com/71134634/220650056-4b86bc62-6d14-4c0f-ae1c-d16174f71674.png)


