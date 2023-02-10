<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 10</h2>
<h3 align=center> February 9, 2023 </h3>
<h4 align=center> Scribes: Matthew Lau, Junghwan Lee</h4>

# Introduction

Why do we care about Rademacher complexity? For one, Rademacher complexity will allow us to study uniform deviation (and bound it!). To recall, for fixed sample $S$, the uniform convergence which we want to minimise is
$$\sup_{h\in \mathcal H} |L(h) - \hat L_S(h)|$$
(note: for ease of computation, we will be ignoring the absolute value $|\cdot |$ for the rest of this lecture.)

Earlier in the class, we have seen Rademacher complexity for finite hypothesis classes, but how do we obtain a bound for an infinite hypothesis class (ie. $|\mathcal H| =\infty$)? In this lecture, we consider a generalised hypothesis class that maps from our feature space to the real values, $\mathcal F \subseteq \{\mathcal X \to \mathbb R\}$. For instance, this generalised hypothesis class $\mathcal F$ can be a "loss" class that maps features to loss values.

## Recap

Last time, we analysed hypothesis class $\mathcal H \subseteq \{\mathcal X \to \{-1, 1\}\}$, where our generalisation error (risk) is defined as $L(h) := \mathbb P_{x, y \sim D} [h(x) \neq y]$ and the empirical error / risk is defined as $\hat L_S(h) := \frac{1}{m}\sum_{i=1}^m \mathbb 1 \{ h(x_i) \neq y_i \}$ for hypothesis $h\in \mathcal H$.

To generalise this notion, we analyse our new hypothesis class $\mathcal F \subseteq \{\mathcal X \to \mathbb R\}$, where our generalisation error (risk) is defined as $L(f) := \mathbb P_{x, y \sim D} [h(x) \neq y]$ and the empirical error / risk is defined as $\hat L_S(f) := \frac{1}{m} \sum_{i=1}^m \mathbb 1 \{ h(x_i) \neq y_i \}$ for hypothesis $f\in \mathcal F$.


**Theorem** Symmetrization. Suppose $\mathcal{F} \subseteq {X \rightarrow \mathbb{R}}$. Then \E_{S~D^m}[\sup){f \in \mathcal{F}}]

*Proof* Refer to [Lecture 07](https://github.com/mltheory/CS7545/wiki/Lecture_07#proof-using-hoeffding)
