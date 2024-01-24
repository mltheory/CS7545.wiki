<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 08</h2>
<h3 align=center> February 1, 2024 </h3>
<h4 align=center> Scribes:</h4>

## Homework
In this problem, we will prove a classical bound on the Rademacher complexity of neural networks. Suppose the input space is $\mathcal{X} = \mathbb{R}^n$ and we have a training set $S=\\{(x_i,y_i)\\}\_{i=1}^m$. Let $\phi:\mathbb{R}\to\mathbb{R}$ be an $L$-Lipschitz activation function such that $\phi(0)=0$ (*e.g.*, the ReLU function). Define the class of neural networks of depth $2\leq j \leq D$ and width $H$ with $\ell_1$-bounded weights recursively as
$$\mathcal{F}\_j \coloneqq \left\\{ x\mapsto \sum_{k=1}^H w_k \phi(f_k(x)): f_k\in \mathcal{F}\_{j-1}, \\|w\\|\_1\leq B_j \right\\}.$$
Here, $\phi$ is applied elementwise, *i.e.*, $\phi(x) = (\phi(x_1), \dots, \phi(x_n))$.

1. **Graded.** Define $\mathcal{F}\_1 \coloneqq \left\\{ x\mapsto \langle w, x \rangle : \\|w\\|\_1\leq B\_1 \right\\}$ and suppose $\\|x_i\\|_\infty\leq C$ for all $1\leq i \leq m$. Prove that
$$\mathfrak{R}_S(\mathcal{F}_1) \leq B_1C \sqrt{\frac{2\log 2n}{m}}.$$
**Hint.** Use Holder's inequality and Massart's lemma.

2. **Graded.** Prove that $\mathfrak{R}\_S(\mathcal{F}\_j) \leq 2LB\_j \mathfrak{R}\_S(\mathcal{F}\_{j-1})$ for $2 \leq j \leq D$. **Hint.** Use Holder's inequality and Talagrand's contraction lemma. You may use part (4) without proof.

3. **Graded.** Use parts (1) and (2) to show an upper bound on the Rademacher complexity of $\mathfrak{R}_S(\mathcal{F}_D)$. (You must use parts (1) and (2)).

4. **Ungraded, optional.** Prove that if a function class $\mathcal{G}$ contains the zero function, then
$$\mathbb{E}\_\sigma \left[\sup\_{g\in\mathcal{G}} \frac{1}{m} \left| \sum\_{i=1}^m \sigma\_i g(x_i) \right|\right] \leq 2\mathfrak{R}\_S(\mathcal{G}).$$

