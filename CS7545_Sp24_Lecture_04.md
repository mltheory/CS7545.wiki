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

Recall Holder's Inequality: $x^Ty = \langle x, y\rangle \le ||x||_a ||y||_b$ where $\frac{1}{a} + \frac{1}{b} = 1$. 

**Solution**: Consider $x = \left[\frac{1}{p_i^{(r-1)/r}}\right]$ and $y = [p_i^{(r-1)/r}]$. Note that each entry of $x$ and $y$ are reciprocals of one another, so we get that the inner product is $\langle x, y\rangle = N$. Applying Holder's inequality with $r$ and $q$ for $\frac{1}{r} + \frac{1}{q} = 1$. Applying Holder's Inequality with $x$, $y$, $||.||_r$ and $||.||_q$:

$$\langle x, y \rangle \le ||x||_q ||y||_p $$

$$N \le \left(\sum_{i=1}^{N}\left(\frac{1}{p_i^{(r-1)/r}}\right)^{r}\right)^{1/r} \left(\sum_{i=1}^{N}(p_i^{(r-1)/r})^{q}\right)^{1/q}$$

$$N \le \left(\sum_{i=1}^{N}\frac{1}{p_i^{r-1}}\right)^{1/r} \left(\sum_{i=1}^{N}(p_i^{1/q})^{q}\right)^{1/q}$$

$$N \le \left(\sum_{i=1}^{N}\frac{1}{p_i^{r-1}}\right)^{1/r} \left(\sum_{i=1}^{N}p_i\right)^{1/q}$$

$$N \le \left(\sum_{i=1}^{N}\frac{1}{p_i^{r-1}}\right)^{1/r} \Rightarrow \boxed{N^r \le \sum_{i=1}^{N}\frac{1}{p_i^{r-1}}} $$

In the above, we use the fact that $\frac{r - 1}{r} = 1 - \frac{1}{r} = \frac{1}{q}$, and $$\sum_{i=1}^{N}p_i = 1$$

## Lecture 4: Convex Analysis (continued)



### Homework

**(a)** Let $f, g$ be convex functions such that $f^* = g$. Write the convex conjugate of $f_{\alpha}(\cdot) = \alpha f(\cdot)$ (where $\alpha \in \mathbb{R}^+$) in terms of $\alpha$ and $g$.

**(b)** Let $f(x) := \sqrt{1 + x^2}$. What is its Fenchel conjugate, $f^*(\theta)$?

