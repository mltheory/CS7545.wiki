<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 14</h2>
<h3 align=center> February 23, 2023 </h3>
<h4 align=center> Scribes: Chunhao Zou, Zheyi Zhang </h4>

This is the final lecture on VC-Dimension, where we will discuss the properties of the growth function, specifically how fast it grows. Furthermore, we want to integrate the properties of the growth function with Rademacher Complexity to derive a generalization error bound for a hypothesis class.

# Recap

These concepts are used in the lecture.

**Growth Function:** Recall the definition of growth function for a hypothesis class $\mathcal H$ is $\Pi_{\mathcal H}(m) = \max_{S \subseteq X, |S| = m} |\mathcal H|_s|$

We saw earlier that the growth function is bounded by $\Pi_{\mathcal H}(m) \leq 2^m$ for a binary function.

However, we still haven't analyzed the behavior of our growth function: how fast does it grow? What can we know about the growth function of a hypothesis class if we know its VC-Dimension, and vice versa?

**Binomial Theorem:** $(a+b)^m = \Sigma_{i=0}^{m}\binom{m}{i}a^{m-i}b^i$

Special case: $(1+x)^m = \Sigma_{i=0}^{m}\binom{m}{i}x^i$.

# Sauer-Shelah Lemma

The Sauer-Shelah Lemma (discovered by two mathematicians in 1974 independently) is the following:

Suppose $VC_{dim}(\mathcal H)=d<\infty$, then $\forall m \in \mathbb N$, 

$$\Pi_\mathcal H(m) \leq \Sigma_{i=0}^d \binom{m}{i}$$.

The proof for the lemma is in the textbook (not discussed in class).

**Why is Sauer-Shelah Lemma important? What are the implications of the lemma?**

If we know the VC-Dimension of a hypothesis class, the lemma would give us a much better bound on the growth function of a hypothesis class than $\Pi_\mathcal H(m) \leq2^m$.

**Corollary:** For $m\geq d$, 

$$\Pi_\mathcal H(m) \leq \left(\frac{em}{d}\right)^d=O(m^d)$$.

**Interpretation of Corollary:** 

The growth function has two behaviors.

1. If $VC_{dim}(\mathcal H)=\infty$, then $\Pi_\mathcal H(m) = 2^m$.
2. If $VC_{dim}(\mathcal H)=d < \infty$, then $\Pi_\mathcal H(m) = 2^m$ for $m< d$, $\Pi_\mathcal H(m) = O(m^d)$ for $m\geq d$.

Previously, we only know from the definition of growth function that $\Pi_\mathcal H(m) = 2^m$ for $m < d$. However, Sauer-Shelah Lemma tells us what the growth function is like for a value of m that is greater than d! In a few seconds, we will give the proof that the growth function increases polynomially (or in more rigorous terms, bound by a polynomial) when $m\geq d$.

Another interpretation of the corollary is that a hypothesis class with finite VC-Dimension can fit a polynomial number of samples; a hypothesis class with infinite VC-Dimension can fit an exponential number of samples. Only hypothesis classes with finite VC-Dimensions can be trained with a polynomial number of samples, otherwise, if a hypothesis class has infinite VC-Dimension, you need an exponential number of samples to train it.

**Proof of Corollary:**

Assume $m \geq d$,

$\Pi_\mathcal H(m) \leq \Sigma_{i=0}^d \binom{m}{i}$.  (From the definition of Sauer-Shelah Lemma)

$\leq \Sigma_{i=0}^d \binom{m}{i}(\frac{m}{d})^{d-i}$. ($(\frac{m}{d})^{d-i}$ is always greater than or equal to 1)

$\leq \Sigma_{i=0}^m \binom{m}{i}(\frac{m}{d})^{d-i}$. ($m\geq d$, we replace d with m)

$=(\frac{m}{d})^{d}\Sigma_{i=0}^m \binom{m}{i}(\frac{m}{d})^{-i}=(\frac{m}{d})^{d}\Sigma_{i=0}^m \binom{m}{i}(\frac{d}{m})^{i}$. (We want to construct an equation that is similar to the binomial theorem)

$=(\frac{m}{d})^{d}\left(1+\frac{d}{m}\right)^m$. (Binomial Theorem, see Recap)

$=\left(\frac{m}{d}\right)^{d}\left(\left(e^{\frac{d}{m}}\right)\right)^m=\left(\frac{em}{d}\right)^{d}=O(m^d)$.

Q.E.D.

# Relationship Between Rademacher Complexity and VC-Dimension

**Proposition:** $\mathfrak{R}(\mathcal{H}) \le \sqrt{\frac{2\log\Pi_\mathcal{H}(m)}{m}}$

**Proof:** The proof used Massart's Lemma: $\mathfrak{A} = \frac{1}{m}\mathbb{E}_\sigma\sup_{a\in A}\sum_{i=1}^m \sigma_i a_i \le $

# Rerivation of a Generalization Error Upper Bound w.r.t. VC-Dimension

**Theorem:** xxx

**Proof: (Note to Zheyi: Even though we proved it at the end of the lecture, I think it is better that we show the proof here. The discussions on model selection and regularization are centered around a tighter bound that we didn't prove in class)**

xxx

**Fact:** During the lecture, we demonstrated the existence of a one-sided upper generalization error bound. However, there is an even stricter bound with respect to $d$, the VC-Dimension of a hypothesis class, that makes error approximation more precise and convenient. (We won't be presenting the proof in this lecture. Nevertheless, for those who are keen to delve deeper, feel free to explore the topic on your own.)

This tighter bound is: 

$$L(h)\leq \hat L_s (h)+O\left(\sqrt\frac{d}{m}\right)$$.

**Interpretation of Fact:** yyy

**Implications on ML Model Selection:** yyy

**Implications on Rademacher-Complexity-based Regularization and Choice of Loss Function During Training of ML Model:** yyy

