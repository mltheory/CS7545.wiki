<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 02</h2>
<h3 align=center> January 11, 2024 </h3>
<h4 align=center> Scribes: Marcus Ma, Yifan Zhao </h4>

### Logistics

### Linear Algebra Review and Inequalities

$$ \usepackage{physics} \norm{x} $$

### Homework
Prove the following norm inequalities. Assume $\mathbf{x} \in \mathbb{R}^N$.

Part a)

$$\\\| \mathbf{x} \\\|_2 \leq \\\| \mathbf{x} \\\|_1 \leq \sqrt N \\\| \mathbf{x} \\\|_2$$

Part b)

$$
\\\| \mathbf{x} \\\|\_\infty \leq \\\| \mathbf{x} \\\|\_2 \leq \sqrt N \\\| \mathbf{x} \\\|\_{\infty}
$$



Part c)

$$\\\| \mathbf{x} \\\|\_\infty \leq \\\| \mathbf{x} \\\|\_1 \leq  N \\\| \mathbf{x} \\\|\_\infty$$

Part d)

$$
\\\| \mathbf{x} \\\|\_p \leq  N^{1/p} \\\| \mathbf{x} \\\|\_\infty \text{ for } p > 1
$$

Part e)

$$
\lim_{p\to+\infty} \\\| \mathbf{x} \\\|\_p = \\\| \mathbf{x} \\\|\_\infty
$$	