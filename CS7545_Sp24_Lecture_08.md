<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 08</h2>
<h3 align=center> February 1, 2024 </h3>
<h4 align=center> Scribes:</h4>

## Homework
In lecture we showed the following one-sided uniform convergence generalization bound: for $\mathcal{H}$ containing functions $h:\mathcal{X}\to\\{-1,1\\}$ such that $|\mathcal{H}|<\infty$ and any $\delta>0$, with probability at least $1-\delta$ over $S\sim\mathcal{D}^m$, the following holds for all $h\in\mathcal{H}$:
$$L(h)\leq \widehat{L}_S(h)+\sqrt{\frac{\log|\mathcal{H}|+\log 1/\delta}{2m}}.$$

This bound shows that the estimation error of the empirical risk minimizer goes to zero with $1/\sqrt{m}$, which is often called the "slow rate". Interestingly, we did not use any properties of $\mathcal{H}$ besides its size. One may wonder whether there is any advantage to choosing a hypothesis class $\mathcal{H}'$ which is the same size as $\mathcal{H}$ but contains "better" functions. In fact, it turns out that if all the functions in $\mathcal{H}'$ have sufficiently low generalization error, we can achieve a "fast rate" of $1/m$.

In order to prove the fast rate bound, we need a more sophisticated concentration bound than Hoeffding's inequality. Let us state *Bernstein's inequality*: Let $Z_1,\dots,Z_m$ be *i.i.d.* random variables with zero mean such that $|Z_i|\leq C$ and $\textnormal{Var}(Z_i)\leq D$ for all $i$. Then for all $\epsilon>0$,
$$\Pr\left[\frac{1}{m}\sum_{i=1}^m Z_i \geq \epsilon \right] \leq \exp\left(\frac{-(m\epsilon^2)/2}{D+(C\epsilon)/3}\right).$$

1. **Graded.** Let $\mathcal{H}$ contain functions $h:\mathcal{X}\to\\{-1,1\\}$ with $|\mathcal{H}|<\infty$. Suppose there exists a function $q:\mathbb{R}\to\mathbb{R}$ such that $L(h)\leq q(m)$ for any $h\in\mathcal{H}$ and $S\subseteq \mathcal{X}$ with $|S|=m.$ Use Bernstein's inequality to prove that for any $\delta>0$, with probability at least $1-\delta$ over $S\sim\mathcal{D}^m$, the following holds for all $h\in\mathcal{H}$:
$$L(h)\leq \widehat{L}_S(h)+\sqrt{\frac{8(\log|\mathcal{H}|+\log 1/\delta)q(m)}{m}}+\frac{4(\log|\mathcal{H}|+\log 1/\delta)}{3m}.$$
**Hint.** First, define the $Z_i$'s and compute $C$ and $D$. Then, the rest will be similar to the proof of our original bound, but with Bernstein instead of Hoeffding. It's OK if you get different constants than are listed here.

2. **Graded.** How should $q(m)$ scale in order to obtain the fast rate? It is sufficient to give an answer like $q(m)=\mathcal{O}(?)$ and explain your reasoning.

3. **Ungraded, optional.** A more general form of Bernstein's inequality holds for a very large class of distributions called *subexponential* distributions. These distributions are roughly characterized by having heavier tails than a Gaussian -- they decay with $e^{-x}$ instead of $e^{-x^2}$ -- and they come up often in machine learning theory. If you would like to learn more, read sections 2.7 and 2.8 of [High-Dimensional Probability](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html).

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

