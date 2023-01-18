<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 03</h2>
<h3 align=center> January 17, 2023 </h3>
<h4 align=center> Scribes: Julia Grigni, Salil Kamath </h4>


# Section 1

part 1 can go here:


# Convexity Theorems and Exercises:
### Theorem 3.1 (Jensen's Inequality)
Jensen's Inequality states that $f$ is convex if and only if, for all random variables $X$, $f[\mathbb{E}(X)] \leq \mathbb{E}[f(X)]$ .
* This is an equivalent, alternate definition of convexity.
  * It is fine to think of this as the true definition of convex functions if that makes more sense to you.

### Theorem 3.2 (Second Order Condition)
Let $f$ be twice-differentiable. Then, $f$ is convex if and only if, $\forall x \in domain(f)$, 
$$\nabla ^2 f(x) \succeq 0 $$ 
* The intuition here is that, if one thinks of the "curvature" as being non-negative, that means the Hessian should be positive semi-definite (PSD).

**Example:**
Let $\vec{x}$ be a 2-dimensional vector, and let $f(\vec{x}) = (x_1 - x_2)^2 = x_1^2 + x_2^2 - 2x_1 x_2$.

$$\begin{align*}
    \nabla f(x) = \begin{bmatrix} 2x_1 - 2x_2 && 2x_2 - 2x_1 \end{bmatrix}
\end{align*}$$

$$\begin{align*}
    \nabla^2 f(x) &= \begin{bmatrix}
        2 & -2 \\
        -2 & 2
        \end{bmatrix}\\
\end{align*}$$

Next, we want to find the eigenvalues of $\nabla^2 f(x)$. Since $\nabla^2 f(x)$ is a $2 \times 2$ matrix with rank 1, 1 one of the eigenvalues is 0. Furthermore, since $tr(A) = \sum_{i=1}^n \lambda_i $, the other eigenvalue must be 4.

Since we have $\lambda_1 = 4$, $\lambda_2=0$, that means $\nabla^2 f(x)$ is PSD. 

Therefore, $f$ is convex.

### Exercise (Nonintuitive PSD)
1. Let $M$ be a PSD matrix. Is it possible that $M_{ii} < 0$?

No, since we would have $M_{ii} = \vec{e}_i^T M \vec{e}_i < 0$, which means that $M$ is not PSD.

2. Can any positive-only matrix have a negative eigenvalue?

Yes, consider the following example:

$$\begin{bmatrix} 1 & 2 \\
 2 & 1\end{bmatrix}$$

This matrix has eigenvalues $\lambda_1=3$, $\lambda_2 = -1$, as found below:

$$\begin{align*}
    0 &= \begin{vmatrix}
        1 - \lambda & 2 \\
        2 & 1 - \lambda
        \end{vmatrix}\\
    &= (1-\lambda)^2 - 4 \\
    &= 1 - 2\lambda + \lambda^2 - 4 \\
    &= \lambda^2 - 2\lambda - 3 \\
    &= (\lambda + 1) (\lambda - 3) \text{, which yeilds } \lambda_1=3, \lambda_2 = -1
\end{align*}$$

* Moral of the story: PSD matrices are nonintuitive, and you need to prove everything

### Note: Checking whether a matrix is PSD
There are at least 2 ways to check whether a matrix is PSD:
1. Compute all of the eigenvalues and check that $\lambda_i \geq 0$ $\forall i \in {1, ..., n}$
2. [Silvester's Criterion](https://matthewhr.wordpress.com/2013/09/08/sylvesters-criterion-for-positive-semidefinite-matrices-i/): Let $M$ be an $n \times n$ Hermitian matrix. Then, $M$ is positive-semidefinite if and only if all the principal minors are nonnegative.
* Real symmetric matrices are all Hermitian.
* A principal minor is the square matrix left over after deleting the row $i$ and column $i$ from $M$.

# Strong Convexity and Smoothness:
### Definition 3.1 (f is $\mu$-strongly convex)
A function $f$ is $\mu$-strongly convex with respect to norm $\lVert \cdot \rVert$ if, $\forall x, y \in domain(f)$,
$$f(x) \geq f(y) + <\nabla f(y), x-y> + \frac{\mu}{2} \lVert y-x \rVert ^2 $$
* Intuition behind this definition and convexity
  * With *convexity*, the function cannot curve down, it can only curve up 
  * With *strong convexity*, the function must curve up by at least some amount

### Definition 3.2 (f is $\mu$-smooth)
A differentiable function $f$ is $\mu$-smooth with respect to norm $\lVert \cdot \rVert$ if, $\forall x, y \in domain(f)$,
$$f(x) \leq f(y) + <\nabla f(y), x - y> + \frac{\mu}{2} \lVert y-x \rVert ^2 $$

### Lemma 3.1 (Shifting eigenvalues)
Let $\alpha \in \mathbb{R}$, and let $M$ be a PSD matrix. Denote the eigenvalues of a matrix M as $eigs(M)$, in the form of a row vector. Then,

$$eigs(M-\alpha I) = eigs(M) - \begin{bmatrix} \alpha & \alpha & ... & \alpha \end{bmatrix} $$

### Note: $\mu$-strong convexity, $\mu$-smoothness and twice differentiability
If $f$ is twice differentiable, then
1. $f$ is $\mu$-strongly convex w.r.t. the 2-norm if and only if, $\forall x \in domain(f)$, $\nabla ^2 f(x) \succeq \mu I $, or equivalently, $\nabla ^2 f(x) - \mu I \succeq 0 $
   * By Lemma 3.1, this is equivalent to the statement that all the eigenvalues of $\nabla ^2 f(x)$ are at least $\mu$.
2. $f$ is $\mu$-smooth w.r.t. the 2-norm if and only if, $\forall x \in domain(f)$, $\nabla ^2 f(x) \preceq \mu I $

**Sidenote**: Smoothness does not depend on complexity, and a function can be neither, both, or either one. For example, $f(x)= \frac{1}{2} \lVert x \rVert ^2$ is both $1$-smooth and $1$-strongly convex.