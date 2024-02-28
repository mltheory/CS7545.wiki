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

$VC(\mathcal{H})$ is the maximum value d in which there exists a sample of size d which is shattered.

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

Let's start by seeing if we can shatter n points.

We will have n points: $e_{i} = (0, ..., 1, ..., 0)$, where the ith coordinate is 1 and the rest are 0.

Our prediction is still $sgn(w^{T}x + b)$. For every classification, we can set the $w_{i} = y_{i}$, where $y_{i}$ is 1 or -1, based on the classification that we are trying to get. If we do this for all permutations, we have shown that all permutations are positive with this set of points, so we can say that for this hypothesis class, the set of size n is shattered.

Let's see if we can shatter n + 1 points.

We can take the same example as with n points with adjustments. We have it, such that the point we added is the origin. The weights we keep the same as with n points, except now, we add a bias of $y_{0}/2$, where $y_{0}$ is what the classification for the origin needs to be in the permutation. Why does this work? This works for the n points that are not the origin, because $|y_{0}/2| < 1$, so it will never change the sign. Therefore, we can do all classifications on the n points. We can also do all permutations for the origin because $sgn(y_{0}/2) = y_{0}$. We have shown that all permutations are positive with this set of points, so we can say that for this hypothesis class, the set of size n + 1 is shattered.

We will now make the claim that VC(Halfspaces in $\mathbb{R}^{n}$) = n + 1.

To prove this, we need to show that there does not exist a set of size n + 2 that is shattered with the hypothesis class. To do this, we will introduce a new theorem.

### Radon's Theorem: Any set of n + 2 points in $\mathbb{R}^{n}$ can be partitioned into 2 sets $x_{1}$ and $x_{2}$ such that the convex hull of $x_{1}$ and $x_{2}$ intersect. $Conv(x_{1}) \cap Conv(x_{2}) \neq \emptyset$

We can show an example in 2 dimensions. Let's say we have 4 points in a square. If we put the top-right corner and bottom-left corner in 1 set and the top-left corner and bottom-right corner in 1 set, we have intersecting convex hulls.

Note: Radon's Theorem states that there exists at least 1 partition such that the convex hulls intersect, NOT that every partition results in convex hulls intersecting.

We can use this to show that we cannot shatter n + 2 points in our halfspace example.

Given: If $X_{1}, X_{2}$ are separated by a hyperplane, where points in $X_{1}$ are positive and $X_{2}$ are negative(or vice versa), the convex hulls are separated.

We know that by Radon, that there exists a partition, such that $X_{1}, X_{2}$ have intersecting hulls. This means that we cannot separate the points by a hyperplane, which means this partition(permutation of classification of points) cannot be achieved by the hypothesis class. This shows that not all permutations are possible, and therefore VC($\mathcal{H}$) = n + 1

### Sauer-Shelah Lemma

Theorem: Suppose VC($\mathcal{H}$) = d. For all m, $\Pi_{\mathcal{H}}(m) \leq \Sigma_{i=0}^{d} \binom{m}{i}$

If $d \geq m: \Pi_{\mathcal{H}}(m) = 2^{m}$

Corollary: VC($\mathcal{H}$) = d for $m \geq d$ then $\Pi_{\mathcal{H}}(m) \leq (\frac{em}{d})^{d} = O(m^d)$

Why is this important? This tells us that the growth function after the VC dimension grows polynomially as a function of m, rather than exponentially as a function of m. If the VC dimension is infinite, then the growth function will just grow exponentially forever.

Theorem: Uniform Convergence VC Dimension Bound

Let $\mathcal{H} \subset \{h: X \in [-1, 1]\} $ 

and VC($\mathcal{H}$) = d, where $d < \infty$

For $\delta > 0$, with probability $\geq 1 - \delta$ over $S ~ D^{m}$ for all $h \in \mathcal{H}$

$L(h) \leq \hat{L}_{s}(h) + \sqrt{\frac{2d log(\frac{em}{d})}{m}} + \sqrt{\frac{log(1/\delta)}{2m}}$

They key term is $\frac{d}{m}$. To get a good bound, we need $m >> d$. We know that the generalization error is bound by 1, anyways. If m and d are relatively equal, our upper bound will be so high that it will not give us any meaningful information. This shows us why we need $m >> d$.

We can also remove the log factors, but that it is outside the scope of this class and is very hard, but removing the logs leads us to:

$L(h) \leq \hat{L}_{s}(h) + O(\sqrt{\frac{d}{m}})$

Proof:

We use 3 specific Tools:
1) Rademacher Generalization Bound: $L(f) \leq \hat{L}_{s}(F) + 2R(F) + \sqrt{\frac{log 1/\delta}{2m}}$
2) Rademacher Growth Function Connection By Massart: $R(\mathcal{H}) \leq \sqrt{\frac{2 log(\Pi_{\mathcal{H}}(m))}{m}}$
3) Saur Shelah Lemma: $\Pi_{\mathcal{H}}(m) \leq (\frac{em}{d})^{d}$

We can basically plug each of these and staple them together.

The following is with probability of $1 - \delta$

$$L(h) \leq \hat{L}_{s}(\mathcal{H}) + R(\mathcal{H}) + \sqrt{\frac{log 1/\delta}{2m}}$$

because We can replace 2R(F) = $R(\mathcal{H})$

$$L(h) \leq \hat{L}_{s}(\mathcal{H}) + \sqrt{\frac{2log \Pi(m)}{m}} + \sqrt{\frac{log 1/\delta}{2m}}$$

by plugging in Rademacher Growth Function Connection By Massart

$$L(h) \leq \hat{L}_{s}(\mathcal{H}) + \sqrt{\frac{2log (\frac{em}{d})^{d}}{m}} + \sqrt{\frac{log 1/\delta}{2m}}$$

$$L(h) \leq \hat{L}_{s}(\mathcal{H}) + \sqrt{\frac{2dlog (\frac{em}{d})}{m}} + \sqrt{\frac{log 1/\delta}{2m}}$$

by plugging Saur Shelah Lemma.

Key Takeaways: If VC dimension is infinity, there is not guarantee for a generalization bound. If it is finite, there is no real guarantee of generalization bound if m is relatively close to d. However, there is a guarantee if $m >> d$.

### Why do we study this? State of MLT Research

Rademacher variables have been there since the 2000s, and VC dimension has been known since the 1970s. These were created pre-deep learning, as deep learning broke everything. How does it break everything? Let's take a neural network. There is a way to compute the VC(NN) approximately be equal to O($w*d$), where width is the number of parameters per layer and d is depth of the network. When looking at networks life GPT, Llama, etc. The VC dimension is massive into the quadrillions and more. When looking at the training data for these deep models, they are large but they are still less than the VC dimension. With these DL models, we do not get the situation where $m >> d$, which is where our generalization bound with VC makes a difference. However, these models show great performance. 

This tells us a couple things. These bounds analyze in a very worst case scenario, while also not really considering the algorithm. For example, for some of these deep models, there are so many ERMs. However, through some gradient descent, one of these ERMs is successful as shown through the performance. There are 2 main questions:

1) How does gradient descent find the best ERM?
2) How does gradient descent find a solution that shows great generalization?

## Homework
1. **Graded.** A simplex in $\mathbb{R}^n$ is the intersection of $n+1$ halfspaces (not necessarily bounded). Prove that the VC-dimension of simplices in $\mathbb{R}^n$ is $\mathcal{O}(n^2\log n)$. **Hint.** Use the Sauer-Shelah lemma and the VC-dimension of halfspaces in $\mathbb{R}^n$.

2. **Challenge, optional, 1 point extra credit.** Prove the best lower bound you can on the VC-dimension of simplices in $\mathbb{R}^n$. You will receive the extra credit point if you either (i) prove a lower bound of $\Omega(n)$ and show a reasonable attempt at improving it, or (ii) prove a lower bound better than $\Omega(n)$.