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

VC(\mathcal{H}) is the maximum value d in which there exists a sample of size d which is shattered.

To prove $VC(\mathcal{H}) = d$:

1) $\exists$ a set of size $d$ which is shattered by $\mathcal{H}$.

2) $\nexists$ a set of size $d + 1$ which is shattered by $\mathcal{H}$.

Question supposed: For a given hypothesis class, if a set of size d is shattered, does that imply for all values less than d, that there exists a set of that size that is shattered?

Answer: Yes!

Let's say we have a sample of size D that is shattered. This means that for every $x_{1}, x_{2}, x_{3}, ..., x_{d}$, every possibility is possible. All we have to do is remove a single element, and we have a sample of size D-1 that is shattered. We can do this for every value less than d, so we now know that if a set of size d is shattered for a given hypothesis class, there exists a set of size d-1, d-2, d-3, .. that is also shattered for the same hypothesis class.

## Half-Space VC-Dimension Example

### Half-Spaces in $\mathbb{R}^{2}$ -> $sgn(w^{T}x + b)$, where w, x in $\mathbb{R}^{2}$ and b in $\mathbb{R}$

What is the VC dimension?

Part 1: Exhibit a set of size d that is shattered

3 points that are non-collinear can be shattered. If we want to classify them as all positive, we have our separating boundary below all the points, and if we want to classify them as all positive, we have our separating boundary above all the points. Since we have 3 non-collinear points, we can draw a line to separate any point from the other 2 points, which allows for all the possible classifications. Since all 8 classifications are possible, we say that for half-spaces in $\mathbb{R}^{2}$, a set of size 3 is shattered.

Let's make the claim that VC($\mathcal{H}$) = 3.

We now need to prove that a set of size d + 1 is not shattered.

Let's take a set of 4 points; can we shatter them?

With 4 points, there are 2 cases: all 4 points lie on the convex hull, or at least one point is inside the convex hull.

Case 1:

If 4 points lie on a convex hull, you cannot do an alternating classifications(+, -, +, -, ..). If you have less than 4 vertices, you cannot do +1 on the vertices and -1 on everything else.

Case 2:

If we have at least one point inside the convex hull, you cannot do +1 on the vertices of the convex hull, and -1 on the point(s) inside the convex hull.

Since these are the two points, we have proven that no set of size 4 is shattered for the hypothesis class, so with that we have proven that the VC($\mathcal{H}$) = 3

### Extension: Halfspaces in $\mathbb{R}^{n}$

## Homework
1. **Graded.** A simplex in $\mathbb{R}^n$ is the intersection of $n+1$ halfspaces (not necessarily bounded). Prove that the VC-dimension of simplices in $\mathbb{R}^n$ is $\mathcal{O}(n^2\log n)$. **Hint.** Use the Sauer-Shelah lemma and the VC-dimension of halfspaces in $\mathbb{R}^n$.

2. **Challenge, optional, 1 point extra credit.** Prove the best lower bound you can on the VC-dimension of simplices in $\mathbb{R}^n$. You will receive the extra credit point if you either (i) prove a lower bound of $\Omega(n)$ and show a reasonable attempt at improving it, or (ii) prove a lower bound better than $\Omega(n)$.