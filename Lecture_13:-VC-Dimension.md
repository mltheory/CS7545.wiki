<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Tyler Labonte </h4>
<h2 align=center> Notes for Lecture 13</h2>
<h3 align=center> February 21, 2023 </h3>
<h4 align=center> Scribes: Nazal Mohamed, Paul Horton</h4>


# VC Dimension:
### Recap (for more details, refer to [Lecture 11](https://github.com/mltheory/CS7545/wiki/Lecture_11:-Introduction-to-VC-Dimensions):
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
**Definition**: The restriction of $\mathcal H$ to $S$ denoted by $\mathcal H|_s$ is

$\mathcal H|_s = \{ (h(x_1),...,h(x_m)):h \in \mathcal H\}$


**Definition**: The growth function $\Pi_{\mathcal H}(m) = \max_{S \subseteq X, |S| = m} |\mathcal H|_s|$

The growth function is bounded by $\Pi_{\mathcal H}(m) \leq 2^m$ for a binary function.

**Definition**: A set of $S$ of size $m$ is shattered by $\mathcal H$ if $|\mathcal H|_s| = 2^m$

$$\iff \Pi_{\mathcal H}(m) = 2^m$$

**Definition**: The VC-dimension 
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

## Examples (Cont.):

1. Closed intervals in $\mathbb{R}$: $VC-dim(\mathcal{H}) = 2$

$$\mathcal{H} = \left \lbrace h : h(x) = \begin{cases} 
1 & \text{if } x \in [a,b] \\
 -1 & \text{otherwise} \end{cases}: a, b \in \mathbb R \right \rbrace$$

For detailed discussion, refer to [Lecture 11](https://github.com/mltheory/CS7545/wiki/Lecture_11:-Introduction-to-VC-Dimensions)

2. Axis-aligned rectangles in $\mathbb{R}^2$: $VC-dim(\mathcal{H}) = 4$. 

$$\mathcal H = \left \lbrace h = \begin{cases}
  \text{+}1 & \text{if } x\in [a, b] \text{ and } y\in [c, d] \\
  \text{−}1 & \text{otherwise}
\end{cases}: a, b, c, d \in \mathbb R \right \rbrace $$

In [Lecture 11](https://github.com/mltheory/CS7545/wiki/Lecture_11:-Introduction-to-VC-Dimensions), we saw that there exists a set of 4 points that can be shattered. Now, we need to show that no set of 5 points can be shattered by axis-aligned rectangles in $\mathbb R^2$. 

Let $\lbrace (x_i, y_i) \rbrace_{i=1}^5$ be any set of 5 points in $\mathbb R^2$. 

Let $m_x = \mathrm{min} \lbrace x_i \rbrace_{i=1}^5$, $M_x = \mathrm{max} \lbrace x_i \rbrace_{i=1}^5$. 

Similarly choose $m_y$ and $M_y$ for the $y_i$ values. If we construct a rectangle $[m_x, M_x] \times [m_y, M_y]$, two situations could arise: the $5^{th}$ point is on the rectangle or inside the rectangle. 

In either case, the points cannot be separated if the $5^{th}$ point has a $-$ label and the remaining points have $+$ label. 

![image](https://user-images.githubusercontent.com/71134634/220647647-b089c004-bb03-4c28-b88b-f4bc5e784877.png)


3. $\mathcal H = \lbrace h : \text{Halfspace in }\mathbb R^2 \rbrace$: $VC-dim(\mathcal H) = 3$.
 
Halfspaces in $\mathbb R^2$ are lines. The separating line should be such that points on one side of the line should be labeled $+$ while points on the other side should be labeled as $-$. For a set of three points which are not collinear, irrespective of the labeling of the points, this can be easily achieved by the line separating the two points with the identical label from the other point. No set of four points can be shattered by a line. If you arrange the points on a circle and label them as shown in the figure below, it can be seen that no line can separate them.

![image](https://user-images.githubusercontent.com/71134634/220652886-f05d51f1-30f3-43d7-be06-d0dd80e43bc8.png)

4. $\mathcal H = \lbrace h : \text{Halfspace in } \mathbb R^n \rbrace$: $VC-dim(\mathcal H) = n+1$.

We can find a set of $n+1$ points in $\mathbb R^n$ and construct a hyperplane that separates them irrespective of their label. 

Let $x_0, x_1, \ldots, x_{n}$ be a set of points in $\mathbb R^n$ such that $x_0$ is the origin and $x_i$ has 1 in the $i^{th}$ coordinate. 

Let $y_0, \cdots, y_{n}$ be an arbitrary set of labels for these points (i.e, $y_i \in \lbrace -1,1 \rbrace$). 

Let $a^Tx + b$ be the hyperplane that separates these points with $a^Tx_i + b \ge 0$ if $y_i = 1$ and $a^Tx_i + b < 0$ if $y_i = -1$.

Plugging in the chosen coordinates $x_1, \cdots, x_{n+1}$, we get that $a_i + b \ge 0$ if $y_i = 1$ and $a_i + b < 0$ if $y_i = -1$. 

In the case of $x_0$, $b \ge 0$ if $y_0 = 1$ and $b < 0$ if $y_0 = -1$. 

The most obvious choice of such $a$ and $b$ are $a = (y_0, y_1, \cdots, y_n)^T$ and $b = \frac{y_0}{2}$ satisfies these requirements. Thus, we get a hyperplane that separates the chosen $n+1$ points irrespective of their labels in $\mathbb R^n$. 

In the next step, we use _Radon's theorem_ to show that no set of $n+2$ points can be shattered in $\mathbb R^n$. 

**Theorem ([Radon's](https://en.wikipedia.org/wiki/Radon%27s_theorem))**: Any set $X$ of $n+2$ points in $R^n$ can be partitioned into two subsets $X_1$ and $X_2$ such that $Conv(X_1) \cap Conv(X_2) \neq \emptyset$.

*Theorem Proof*: Refer Theorem 3.4 in [_Foundations of Machine Learning_](https://www.amazon.com/Foundations-Machine-Learning-Adaptive-Computation/dp/026201825X)

Coming back to our problem, consider any set $X$ of $n+2$ points in $\mathbb R^n$.
 
By Radon's theorem, they can be partitioned into two sets $X_1$ and $X_2$ such that their convex hulls intersect. 

Note that if two sets of points can be separated by a hyperplane, then their convex hulls can also be separated by the same hyperplane (For more details, see [Hyperplane Separation Theorem](https://en.wikipedia.org/wiki/Hyperplane_separation_theorem)). 

Therefore, $X_1$ and $X_2$ cannot be separated by a hyperplane. An illustration in $\mathbb R^2$ is given in the figure below.

![image](https://user-images.githubusercontent.com/71134634/220506639-c8215fc9-4b7f-48d2-a529-4d85f8e23a8d.png)

 

 5. $\mathcal H = \lbrace \text{all convex polygons in } \mathbb R^2 \rbrace$ has $VC-dim(\mathcal H) = \infty$.

Depending on the number of points and labels, a convenient polygon can be chosen to shatter any number of points (_see fig for illustration_).

![image](https://user-images.githubusercontent.com/71134634/220649944-0fc05e36-47e7-4510-bea4-e0a5087b3a92.png)


![image](https://user-images.githubusercontent.com/71134634/220650056-4b86bc62-6d14-4c0f-ae1c-d16174f71674.png)

6. $\mathcal H = \lbrace h(x) = \sin \alpha x: \alpha \in \mathbb R \rbrace$ has $VC-dim(\mathcal H) = \infty$.

Depending on the distribution of the points and labels, an $\alpha$ can be chosen to shatter any number of points. 

