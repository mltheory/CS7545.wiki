<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 08</h2>
<h3 align=center> February 02, 2023 </h3>
<h4 align=center> Scribes: Rahul Aggarwal, Ignat </h4>


# Generalization Bounds for Finite Sets

We first revisit a key result regarding hypothesis classes:

**Theorem 8.1** Let $\mathcal{H}$ be a *finite* hypothesis class. Then for any $\delta > 0$ with probability $1 - \delta$ over a sample $S \sim D^n$, the following holds for all $h \in \mathcal{H}$

$$L(h) \le \hat{L}_S(h) + \sqrt{\frac{\log{|H|} + \log{\frac{1}{\delta}}}{2m}}$$

*Proof* Refer to [Lecture 07](https://github.com/mltheory/CS7545/wiki/Lecture_07#proof-using-hoeffding)

Note that typically, finite classes are very rare in the real world, and only commonly appear when we restrict the number of bits used to represent the parameters in our models. Therefore, we would like to apply **Uniform Convergence** to infinite hypothesis classes as well. To do this, we need to define another measure of complexity.

# Complexity of Infinite Hypothesis Classes

Before we formally define a notion of complexity, we note that there are many such metrics that could potentially be used (and which we might revisit later):

**Ideas:**
1. \# of parameters
2. How many random labels can it fit?
3. Difficulty of approximating functions
4. Absolute difference in function values.

All these ideas are important, but we focus on (2) and (4).

## Rademacher Complexity

The Rademacher complexity of a class of functions measures how expressive the class is by measuring how well the class can fit random noise. To formally define this notion, say we have an infinite hypothesis class $\mathcal{H}$, a training sample $S$, and a class of functions $\mathcal{F}$ such that$

$$\begin{align*}
    \mathcal{H} &\subseteq \lbrace h : \mathcal{X} \to \lbrace -1, 1 \rbrace \rbrace \\
    S &= \lbrace (x_i, y_i) \rbrace_{i = 1}^m \sim D^m \\
    \mathcal{F} &\subseteq \lbrace f : \mathcal{X} \to \mathcal{R} \rbrace
\end{align*}$$

Additionally, we define two key concepts:

**Definition 8.1:** A Rademacher Random Variable takes on values $\pm 1$ and is defined as such:

$$\sigma_i = \begin{cases}
\\;\\;\\, 1 & \text{w.p } \frac{1}{2} \\
-1 & \text{w.p } \frac{1}{2} \\
\end{cases}$$

**Definition 8.2:** A Rademacher Random Vector is a vector $\sigma$ such that

$$\sigma = (\sigma_1, \ldots, \sigma_m)$$

**Definition 8.3:** The Empirical Rademacher Complexity of the function class $\mathcal{F}$ with respect to a sample $S$ is

$$\hat{R}_S(\mathcal{F}) = \mathbb{E}\left[\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^m \sigma_i f(x_i)\right]$$

**Definition 8.4:** Given a distribution $D^m$, the Rademacher complexity of $\mathcal{F}$ with respect to $D^m$ is 
$$\underset{S \sim D^m}{\mathbb{E}}\left[\hat{R}_S(\mathcal{F})\right]$$

### Interpretations of Rademacher Complexity

There are two key interpretations of Rademacher Complexity:

1. We can think of $\sigma$ (the Rademacher random vector) as a partition of the training sample $S$. We know that $\sigma_i \in \lbrace -1, 1 \rbrace$, which means that $\sigma$ partitions function values of $f$ into two groups. With this in mind, we can rewrite (8.3) as
 
$$\hat{R}_S(\mathcal{F}) = \frac{1}{m} \mathbb{E}\left[\sup_{f \in \mathcal{F}} \left(\sum_{\sigma_i=1} f(x_i) - \sum_{\sigma_j=-1}f(x_j)\right)\right]$$

We see now that the inner portion of the expectation asks: "Given a partition $\sigma$, find the maximum difference between groups of function values".

2. The second interpretation starts with writing $\vec{f} = (f(x_i), \ldots, f(x_m))$. Then, we can rewrite (8.3) as

$$\hat{R}_S(\mathcal{F}) = \frac{1}{m} \mathbb{E}\left[\sup_{f \in \mathcal{F}} \langle \sigma, \vec{f} \rangle\right]$$

where we are trying to maximize the correlation between a random vector $\sigma$ and $\vec{f}$. Regardless of interpretation, the keypoing here is that as $\hat{R}_S(\mathcal{F})$ increases, so too does the complexity of the function class $\mathcal{F}$.