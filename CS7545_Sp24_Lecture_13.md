<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 13</h2>
<h3 align=center> February 27, 2024 </h3>
<h4 align=center> Scribes: Raj Janardhan, Anshul Mittal</h4>

Next Tuesday, we have an exam!

Quick Refresher:

$$\mathcal{H}|s = \{(H(x_{1}), ..., H(s_{m}| h \in \mathcal{H}\})$$

$$\Pi_{\mathcal{H}}(m) = \max_{{S \subset X, |S| = m}} |\mathcal{H}|s|$$

$$\Pi_{\mathcal{H}}(m) \leq 2^{m}$$ 

This is for binary classification. You can replace the 2 with the number of classes for classification.

$$|\mathcal{H}|s| = 2^{m}$$

The above means that the set S is shattered.

VC(H) is the maximum value d in which there exists a sample of size d which is shattered.

To prove $VC(\mathcal{H}) = d$:

1) $\exists$ a set of size $d$ which is shattered by $\mathcal{H}$.

2) $\nexists$ a set of size $d + 1$ which is shattered by $\mathcal{H}$.

Question supposed: For a given hypothesis class, if a set of size d is shattered, does that imply for all values less than d, that there exists a set of that size that is shattered?

Answer: Yes!

Let's say we have a sample of size D that is shattered. This means that for every $x_{1}, x_{2}, x_{3}, ..., x_{d}$, every possibility is possible. All we have to do is remove a single element, and we have a sample of size D-1 that is shattered. We can do this for every value less than d, so we now know that if a set of size d is shattered for a given hypothesis class, there exists a set of size d-1, d-2, d-3, .. that is also shattered for the same hypothesis class.

## Half-Space VC-Dimension Example

1) Half-Spaces in $\mathbb{R}^{2}$ -> 

## Homework
1. **Graded.** A simplex in $\mathbb{R}^n$ is the intersection of $n+1$ halfspaces (not necessarily bounded). Prove that the VC-dimension of simplices in $\mathbb{R}^n$ is $\mathcal{O}(n^2\log n)$. **Hint.** Use the Sauer-Shelah lemma and the VC-dimension of halfspaces in $\mathbb{R}^n$.

2. **Challenge, optional, 1 point extra credit.** Prove the best lower bound you can on the VC-dimension of simplices in $\mathbb{R}^n$. You will receive the extra credit point if you either (i) prove a lower bound of $\Omega(n)$ and show a reasonable attempt at improving it, or (ii) prove a lower bound better than $\Omega(n)$.