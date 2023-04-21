<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 25</h2>
<h3 align=center> April 18, 2023 </h3>
<h4 align=center> Scribes: Kevin Rojas, Xuhan Zhao </h4>

# Generalization and Complexity in Deep Learning

Recall that if we have $H \subset \{ h : X \to \{-1,1\} \}$ a set of classifier functions and $S = \{x_i\}_{i=1}^m$ a set of samples. We can define:

$$ H |_S = \{ (h(x_1), \dots, h(x_m)) : h \in H \} $$

** Definition (Growth Function) ** We can define the growth function as : 

$$ \Pi_H(m) = \max\limits_{\substack{|S| = m \\ S \subset X} | H|_S | $$

** Definition (Shattering) ** We say that a set $S \subset X$ is shattered if and only if: 

$$ | H|_S | = 2^m$$ 

Or the same thing if $\Pi_H(m) = 2^m$. 

**Definition(VC-Dimension)** We define the VC dimension as: 

$$ \mathop{VC-dim}(H) = \max{m : \Pi_H(m) = 2^m} $$ 

# Bounds for binary-valued activation networks

**Thm:** Each activation function computes a binary-valued function. Let $\mathcal{H}_i$ be the class of hypothesis computed by node $u_i$. 

Denote $$d_i = VC_{dim}(\mathcal{H}_i)$$

$$d = \sum_{i=1}^U d_i$$

Then for $m \geq \max d_i$, $$\Pi_{\mathcal{H}} (m) \leq \prod_{i=1}^U \Pi_{\mathcal{H}_i} (m) \leq (\frac{emU}{d})^d$$.

**Cor:** Suppose all activations are linear thresholds (e.g. $sign(w^Tx$)). Then for $m \geq W$, $$\Pi_{\mathcal{H}}(m) \leq (\frac{emU}{w})^w$$ which implies $$VC_{dim}(\mathcal{H}) \leq 2W\log_2(\frac{2eU}{\log 2}) = \mathcal{O}(W\log U)$$

**Proof of corollary from the theorem:**

Recall if $\mathcal{G}$ is a class of linear thresholds, i.e. hyperplanes in $\mathbb{R}^k$, then $VC_{dim} (\mathcal{G}) = k+1$. Let $deg(u)$  denote the in-degree of node $u$. Then

$$\begin{align*}
d &= \sum_{i=1}^U VC_{dim} (\mathcal{H}_i) \\
&\leq \sum_{i=1}^U (deg(u_i) + 1) \\
&= \sum_{i=1}^U deg(u_i) + \sum_{i=1}^U 1 = W
\end{align*}$$

**Proof of theorem:**

1) We first want to show $$\Pi_{\mathcal{H}}(m) \leq \prod_{i=1}^U \Pi_{\mathcal{H}_i}(m)$$

**Def:** topological ordering is an assignment $u_1, u_2, \dots, u_u$ such that $u_i$ receives inputs only from inputs nodes and $u_j$, with $1 \leq j \leq i$.

Since the feed forward neural network is acyclic, it's guaranteed that there exists a topological ordering of all the nodes. Let $u_1, u_2, \dots, u_u$ be a topological ordering of the nodes in neural network.

The key idea is that the output $u_i$ depends on 1) input nodes 2) output from $u_j$, with $1 \leq j \leq i$ 3) function computed at $u_i$ so we can perform induction on $i$. For $u_1$, there are $\Pi_{u_1}(m)$ ways that $u_1$ could classify $S$. $u_2$ may receive inputs from input and $u_1$. If these are fixed, there are $\Pi_{u_2}(m)$ ways that $u_2$ could classify $S$. Therefore, the network up to $u_2$ can classify $S$ is bounded by $\Pi_{u_1}(m) * \Pi_{u_2}(m)$. 

By induction, $$\Pi_{\mathcal{H}}(m) \leq \prod_{i=1}^U \Pi_{\mathcal{H}_i}(m)$$ 

and $VC_{dim}(\mathcal{H}) = \mathcal{O}(W\log U)$.

2) Then we want to prove the second half of the inequality, namely $$\prod_{i=1}^U \Pi_{\mathcal{H}_i} (m) \leq (\frac{emU}{d})^d$$

Since $m \geq \max_i d_i$, we can apply Sauer-Shelah Lemma to each of the terms and have 

$$\prod_{i=1}^U \Pi_{\mathcal{H}_i} (m) \leq \prod_{i=1}^U (\frac{em}{d_i})^{d_i}$$

Product is difficult to work with, so we take log and equivalently we want to bound $$\sum_{i=1}^U d_i \log\frac{em}{d_i}$$

We can perform affine scaling using the fact that $$\sum_{i=1}^U \frac{d_i}{d} = 1$$

$$\begin{align*}
\sum_{i=1}^U d_i \log\frac{em}{d_i} &\leq \frac{1}{d} \sum_{i=1}^U d_i \log (\frac{em}{d_i}) + \log (\frac{d}{em}) \\
&= \sum_{i=1}^U \frac{d_i}{d} \log (\frac{em}{d_i}) + \sum_{i=1}^U \frac{d_i}{d} \log (\frac{d}{em}) \\
&= \sum_{i=1}^U \frac{d_i}{d} \log (\frac{d}{d_i})
\end{align*}$$