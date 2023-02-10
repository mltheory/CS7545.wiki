<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 10</h2>
<h3 align=center> February 9, 2023 </h3>
<h4 align=center> Scribes: Matthew Lau, Junghwan Lee</h4>

**Introduction**

Why do we care about Rademacher complexity? For one, Rademacher complexity will allow us to study uniform deviation (and bound it!). To recall, for fixed sample $S$, the uniform convergence which we want to minimise is
$$\sup_{h\in \mathcal H} |L(h) - \hat L_S(h)|$$
(note: for ease of computation, we will be ignoring the absolute value $|\cdot |$ for the rest of this lecture.)

We have seen Rademacher complexity for finite hypothesis classes, but how do we obtain a bound for an infinite hypothesis class (ie. $|\mathcal H| =\infty$)? In this lecture, we consider a generalised hypothesis class that maps from our feature space to the real values, $\mathcal F \subseteq \{\mathcal X \to \mathbb R\}$. For instance, this generalised hypothesis class $\mathcal F$ can be a "loss" class that maps features to loss values.




**Theorem** Symmetrization. Suppose $\mathcal{F} \subseteq {X \rightarrow \mathbb{R}}$. Then \E_{S~D^m}[\sup){f \in \mathcal{F}}]

*Proof* Refer to [Lecture 07](https://github.com/mltheory/CS7545/wiki/Lecture_07#proof-using-hoeffding)
