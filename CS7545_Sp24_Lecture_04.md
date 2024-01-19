<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 04</h2>
<h3 align=center> January 18, 2024 </h3>
<h4 align=center> Scribes: Siddharth M. Sundaram, Ricardo </h4>

## Announcements

* Tuesday ($\text{23}^{\text{rd}}$ January 2024) may be virtual as Prof. Jake may be out of town. 

## Homework Problem (discussed in class)

**Problem**: Use Holder's Inequality to show:

$$ N^r \le \sum_{i=1}^{N} \frac{1}{p_i^{r - 1}} $$

where $r > 1, \overrightarrow{p} \in \Delta_N, p_i > 0 \forall i$, where:

$$\Delta_N := \{ \overrightarrow{v} \in \mathbb{R}^{N}: \sum_{i=1}^{N} v_i = 1, v_I \ge 0 \forall i \}$$



## Lecture 4: Convex Analysis (continued)



### Homework

**(a)** Let $f, g$ be convex functions such that $f^* = g$. Write the convex conjugate of $f_{\alpha}(\cdot) = \alpha f(\cdot)$ (where $\alpha \in \mathbb{R}^+$) in terms of $\alpha$ and $g$.

**(b)** Let $f(x) := \sqrt{1 + x^2}$. What is its Fenchel conjugate, $f^*(\theta)$?

