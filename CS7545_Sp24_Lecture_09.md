<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 09</h2>
<h3 align=center> February 13, 2024 </h3>
<h4 align=center> Scribes: Vedaant Shah, Jerry Xiong</h4>

## Rademacher Complexity: Setting
Recall that in our setting for defining Rademacher complexity, we are working with an input space $X$, distribution $D$ over $X$, and a function class $\mathcal{F}\subseteq \\{f:X\to\mathcal{R}\\}$. One way (not mentioned last time) to interpret $\mathcal{F}$ is to view it as representing a class of loss functions, in which we wish to quantify how complex the our loss function class is using Rademacher complexity.

We then define a Rademacher random variable as $\sigma_i$ which takes values 1 and -1 with probability 0.5 each. A Rademacher random vector is defined as $\sigma=(\sigma_1,...\sigma_m)$ where each $\sigma_i$ is an independent Rademacher random variable. From here, we defined the empirical Rademacher complexity of $\mathcal{F}$ with respect to some iid sample $S=\\{x_1,...x_m\\}\sim D^m$ as 
$$\hat{R_S}(\mathcal{F})=\mathbb{E}\_{\sigma} [\sup\_{f \in \mathcal{F}}\frac{1}{m}\sum_{i=1}^m \sigma_i f(x_i)]$$ We then defined the general Rademacher complexity of $\mathcal{F}$ on $X$ as $R(F)=\mathbb{E}\_{S\sim D^m}[\hat{R_S}(\mathcal{F})]$.

## Rademacher Complexity: Basic Examples
Now, let us consider some basic examples of Rademacher complexity. 

As the first example, let $X\subseteq \mathcal{R}, S=\\{0,1\\}, \mathcal{F}=\\{f\\}$ where $f(x)$ is defined as $1$ when $x\geq 1$ and $-1$ otherwise. Thus, we have $$\hat{R_S}(\mathcal{F})=\mathbb{E}\_{\sigma}[\sup\_{f \in \mathcal{F}}\frac{1}{m}\sum_{i=1}^m \sigma_i f(x_i)]=\frac{1}{2}\mathbb{E}\_{\sigma}[\sum_{i=1}^2 \sigma_i f(x_i)]$$ since $m=2$ and $\mathcal{F}$ only contains $f$, allowing us to remove the sup. From here, note that $\sigma$ can be either $(-1, -1), (-1, 1), (1, -1), (1, 1)$, each with probability $\frac{1}{4}$, allowing us to expand the expectation to get
$$\frac{1}{2}(\frac{1}{4}(-1f(0)-1f(1))+\frac{1}{4}(-1f(0)+1f(1))+\frac{1}{4}(1f(0)-1f(1))+\frac{1}{4}(1f(0)+1f(1)))=$$
$$\frac{1}{2}\*\frac{1}{4}(-1\*(-1)-1\*1-1\*(-1)+1\*1+1\*-1-1\*1+1\*(-1)+1\*1)=\frac{1}{8}(1-1+1+1-1-1-1+1)=\frac{1}{8}(0)=0$$

As a remark, it can also be shown that the Rademacher complexity will always be 0 if $\mathcal{F}$ contains only 1 function, regardless of what that function is. Additionally, the Rademacher complexity will always be lower bounded by 0, which is thus achieved when $\mathcal{F}$ contains only 1 function.

As another example, consider a function $g$ where $g(x)=1$ when $x\geq 0$ and $-1$ otherwise. Now, let $G=\\{f, g\\}$ and $S=\\{0,1\\}$
We have:
$$\hat{R_S}(\mathcal{G})=\mathbb{E}\_{\sigma}[\sup\_{h \in \mathcal{G}}\frac{1}{m}\sum_{i=1}^m \sigma_i h(x_i)]=\frac{1}{8}\sum_{\sigma}\sup_{h\in G} \sum_{i=1}^2 \sigma_ih(x_i)$$ where the $\frac{1}{8}$ comes from the same logic as above since $m=2$ and each choice of $\sigma$ has probability $\frac{1}{4}$. From here, note that:
```math
\begin{align*}
\sigma=(-1, -1)\implies \sup_{h\in G} \sum_{i=1}^2 \sigma_ih(x_i)=\max(-1f(0)-1f(1),-1g(0)-1g(1))=\max(1-1, -1-1)=0 \\
\sigma=(-1, 1)\implies \sup_{h\in G} \sum_{i=1}^2 \sigma_ih(x_i)=\max(-1f(0)+1f(1),-1g(0)+1g(1))=\max(1+1, -1+1)=2 \\
\sigma=(1, -1)\implies \sup_{h\in G} \sum_{i=1}^2 \sigma_ih(x_i)=\max(1f(0)-1f(1),1g(0)-1g(1))=\max(-1-1, 1-1)=0 \\
\sigma=(1, 1)\implies \sup_{h\in G} \sum_{i=1}^2 \sigma_ih(x_i)=\max(1f(0)+1f(1),1g(0)+1g(1))=\max(-1+1, 1+1)=2
\end{align*}
```
Substituting into above, we thus get $$\hat{R_S}(\mathcal{G})= \frac{1}{8}(0+2+0+2)=\frac{1}{2}$$
As another remark, note that the we increased the size of our function class by adding $g$ to $\mathcal{F}$ to get $\mathcal{G}$ and observed an increase in the Rademacher complexity, which intuitively makes sense since we can are taking the sup inside the expectation over a superset of $\mathcal{F}$, so we should be able to produce a value at least as large as before.

## Rademacher Complexity: Linear Classifiers

Suppose the function class is the space of linear classifiers:
$$\mathcal{F} = \\{ x \to \langle w, x \rangle : \| w \|_2 \le B\\}$$
and $S$ is
$$S = \\{x_1, \ldots, x_m  : \forall i, \| x_i \| \le C \\}.$$
Then, the Empirical Rademacher complexity is bounded by
$$\mathfrak{R}_S(\mathcal{F}) \le \frac{BC}{\sqrt m}.$$

### Proof:
```math
\begin{align*}
\mathfrak{R}_S (\mathcal{F})
&= \mathbb{E}_{\sigma} \sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^m \sigma_i f(x_i) \\
&= \frac 1m \mathbb{E}_{\sigma} \sup_{w, \| w \|_2 \le B} \sum_{i=1}^m \sigma_i \langle w, x_i \rangle  \\
&= \frac 1m \mathbb{E}_{\sigma} \sup_{w, \| w \|_2 \le B} \langle w, \sum_{i=1}^m \sigma_i x_i \rangle \\
&\le \frac 1m \mathbb{E}_{\sigma} \sup_{w, \| w \|_2 \le B} \| w \|_2 \| \sum_{i=1}^m \sigma_i x_i \|_2 \quad\text{by Cauchy-Schwarz} \\
&\le \frac 1m \mathbb{E}_{\sigma} B \| \sum_{i=1}^m \sigma_i x_i \|_2 \quad\text{since norm bounded by $B$} \\
&= \frac Bm \mathbb{E}_{\sigma} \| \sum_{i=1}^m \sigma_i x_i \|_2] \\
&= \frac Bm \mathbb{E}_{\sigma} \sqrt{ \| \sum_{i=1}^m \sigma_i x_i \|_2^2 } \quad\text{squaring and sqrting inside} \\
&\le \frac Bm \sqrt{ \mathbb{E}_{\sigma} \| \sum_{i=1}^m \sigma_i x_i \|_2^2 } \quad\text{by Jensen's inequality: square root is concave} \\
&= \frac Bm \sqrt{ \mathbb{E}_{\sigma} \left\langle \sum_{i=1}^m \sigma_i x_i, \sum_{i=1}^m \sigma_i x_i \right\rangle } \quad\text{by def. of norm} \\
&= \frac Bm \sqrt{ \mathbb{E}_{\sigma} \sum_{i, j \in [m]} \langle \sigma_i x_i, \sigma_j x_j \rangle } \\
&= \frac Bm \sqrt{ \sum_{i, j \in [m]} \mathbb{E}_{\sigma} \langle \sigma_i x_i, \sigma_j x_j \rangle } \\
&= \frac Bm \sqrt{ \sum_{i \in [m]} \mathbb{E}_{\sigma} \sigma_i^2 \langle x_i, x_i \rangle + \sum_{i, j \in [m], i \ne j} \mathbb{E}_{\sigma} \sigma_i \sigma_j \langle x_i, x_j \rangle } \\
&= \frac Bm \sqrt{ \sum_{i \in [m]} \langle x_i, x_i \rangle \mathbb{E}_{\sigma} \sigma_i^2 + \sum_{i, j \in [m], i \ne j} \langle x_i, x_j \rangle \mathbb{E}_{\sigma_i} [\sigma_i] \mathbb{E}_{\sigma_j} [\sigma_j]  } \quad\text{$\sigma_i, \sigma_j$ are independent for $i \ne j$} \\
&= \frac Bm \sqrt{ \sum_{i \in [m]} \langle x_i, x_i \rangle} \quad\text{since $\mathbb E[\sigma_i] = 0$ and $\sigma_i^2$ is always 1} \\
&= \frac Bm \sqrt{ mC^2} \quad\text{since $\| x_i \|_2 \le C$} \\
&= \frac{BC}{\sqrt m}
\end{align*}
```

## Why Rademacher Complexity?
1. Easy to work with, has nice properties (see below)
2. Lets you get a nearly tight bound on uniform deviations

## Homework
In this problem, we will prove a classical bound on the Rademacher complexity of neural networks. Suppose the input space is $\mathcal{X} = \mathbb{R}^n$ and we have a training set $S=\\{(x_i,y_i)\\}\_{i=1}^m$. Let $\phi:\mathbb{R}\to\mathbb{R}$ be an $L$-Lipschitz activation function such that $\phi(0)=0$ (*e.g.*, the ReLU function). Define the class of neural networks of depth $2\leq j \leq D$ and width $H$ with $\ell_1$-bounded weights recursively as
$$\mathcal{F}\_j \coloneqq \left\\{ x\mapsto \sum_{k=1}^H w_k \phi(f_k(x)): f_k\in \mathcal{F}\_{j-1}, \\|w\\|\_1\leq B_j \right\\}.$$

1. **Graded.** Define $\mathcal{F}\_1 \coloneqq \left\\{ x\mapsto \langle w, x \rangle : \\|w\\|\_1\leq B\_1 \right\\}$ and suppose $\\|x_i\\|_\infty\leq C$ for all $1\leq i \leq m$. Prove that
$$\mathfrak{R}_S(\mathcal{F}_1) \leq B_1C \sqrt{\frac{2\log 2n}{m}}.$$
**Hint.** Use Holder's inequality and Massart's finite class lemma.

2. **Graded.** Prove that $\mathfrak{R}\_S(\mathcal{F}\_j) \leq 2LB\_j \mathfrak{R}\_S(\mathcal{F}\_{j-1})$ for $2 \leq j \leq D$. **Hint.** Use Holder's inequality and Talagrand's contraction lemma. You may use part (4) without proof.

3. **Graded.** Use parts (1) and (2) to show an upper bound on the Rademacher complexity of $\mathfrak{R}_S(\mathcal{F}_D)$. (You must use parts (1) and (2)).

4. **Ungraded, optional.** Prove that if a function class $\mathcal{G}$ contains the zero function, then
$$\mathbb{E}\_\sigma \left[\sup\_{g\in\mathcal{G}} \frac{1}{m} \left| \sum\_{i=1}^m \sigma\_i g(x_i) \right|\right] \leq 2\mathfrak{R}\_S(\mathcal{G}).$$