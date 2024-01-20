<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 03 - Convex Analysis</h2>
<h3 align=center> January 16, 2024 </h3>
<h4 align=center> Scribes: Elias Izmirlian, Carlos Vargas</h4>

### Announcements
Exams moved one week forward:
* Exam 1: 1/30 -> 2/6
* Exam 2:  2/27 -> 3/5
* Exam 3:  4/2 -> 4/9

<p> HWs due 4 - 7 days before Exam, Bonus points for submitting homeworks early </p>
<p> Exam content will largely overlap with homework content - "In the same zone as homework problems" </p>

### Last Time
**Dual Norms** \
Given a norm  $‖⋅‖$  on $\mathbb{R}^n$, the dual norm $‖⋅‖_∗$  is defined as $‖ \vec{y} ‖_∗ = \sup\limits _{x \in \mathbb{R}^n, ||x|| \geq 1}⁡ \langle \vec{x},\vec{y} \rangle$ \
Alternately, $‖ \vec{y} ‖_∗ = \sup\limits_⁡{x \in \mathbb{R}^n, x \neq 0} \frac{\langle \vec{x}, \vec{y} \rangle}{‖x‖}$ \




### Homework

1. Let $p$ lie in the probability simplex $\Delta\_N$ and have all entries greater than 0. That is,
$$\sum\_{i=1}^N p\_i = 1 \text{ and } p\_i > 0 \text{ for } i=1,\ldots,N.$$
- Prove using Hölder's Inequality that $$\sum\_{i=1}^N \frac{1}{{p\_i}^{q-1}} \geq N^q \text{ for any } q > 1$$
- Prove that $$\sum_{i=1}^N \left(p_i + \frac 1 {p\_i} \right)^2 \geq N^3 + 2N + 1/N$$
2. Convexity:
- Show that the following function is convex on the domain $p \in \Delta_N$:
$$f(p) = \sum_{i=1}^N p_i \log p_i.$$
- Show that if a differentiable function $g$ is convex then it satisfies the ``gradient monotonicity property:

$$ (\nabla g(x) - \nabla g(y))^T(x - y) \geq 0 \text{ for all } x,y \in \text{dom}(g)$$