<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 04</h2>
<h3 align=center> January 19, 2023 </h3>
<h4 align=center> Scribes: Suvan Adhikari, Sooraj Karthik </h4>

# Announcements
- Homework must be typed, but using LaTeX is optional.
- Office Hours will be posted soon. These office hours will be done primarily virtually, but in-person office hours are possible.

# Fenchel Conjugacy
**Definition 4.1 (Fenchel Conjugate):** Given a convex function $f: \mathbb{R}^n \rightarrow \mathbb{R}$, its Fenchel conjugate, or dual, $f^\*$ is defined as:
$$f^\*(\theta) = \sup_{x\in Dom(f)}(\langle x, \theta \rangle - f(x))$$
- Intuition: In a strictly convex function $f$, there is a unique mapping $f(x) \leftrightarrow \nabla f(x)$. The Fenchel conjugate maps from the gradient to the value. Note that a strictly convex function is one where, for all $0 < \alpha < 1$ and all $x, y \in Dom(f)$, $$f(\alpha x + (1 - \alpha) y) > \alpha f(x) + (1 - \alpha) y$$ that is, the linearization between any two points lies strictly above the function.
- Note that $f^\*$ may have different units than $f$ - therefore, $\theta$ is used as the argument for $f^\*$ rather than $x$.

**Examples:**
- The dual of $f(x) = \frac{1}{2}(||x||_2)^2$ is $f^\*(\theta) = \frac{1}{2}(||\theta||_2)^2$.
- The dual of $f(x) = \frac{1}{2}x^TMx$, where M is PSD, is $f^\*(\theta) = \frac{1}{2}\theta^TM^{-1}\theta$. The proof for a strictly positive definite matrix M is below.
    - Begin with the definition of the Fenchel conjugate. Using $f(x) = \frac{1}{2}x^TMx$ gives $f^\*(x) = \sup_x(\langle x, \theta \rangle - \frac{1}{2}x^TMx)$. To find the supremum, take the derivative of the expression $\Phi = \langle x, \theta \rangle - \frac{1}{2}x^TMx$. $\frac{d\Phi}{dx} = \theta - Mx$.
        - Intuitively, $\langle x, \theta \rangle$ is similar to $x\theta$, leading to the derivative $\theta$. Similarly, $\frac{1}{2}x^TMx$ is similar to $\frac{1}{2}Mx^2$, giving the derivative $Mx$. Proofs for these derivatives can be found [here](https://math.stackexchange.com/questions/3270789/partial-derivative-of-a-dot-product-with-respect-to-one-of-its-vectors) and [here](https://math.stackexchange.com/questions/482742/how-to-calculate-the-gradient-of-xt-a-x).
    - Rearranging $Mx=\theta$ gives the result $x=M^{-1}\theta$ - this is valid because all PD matrices have strictly positive eigenvalues, and are therefore invertible. Plugging this result into the original expression results in $f^\*(\theta) = \frac{1}{2}\theta^TM^{-1}\theta$. (Note that the inverse of a PD matrix is also PD, since the eigenvalues of an inverse matrix are the reciprocals of the eigenvalues of the original matrix, and the inverse of a symmetric matrix is symmetric).

**Facts about Fenchel Conjugacy**
- If *f* is [closed](https://en.wikipedia.org/wiki/Closed_convex_function), then $(f^\*)^\* = f$.
- If *f* is differentiable and strictly convex, then $\nabla f$ and $\nabla (f^\*)$ are inverse maps. That is, $\nabla f^\*(\nabla f(x)) = x$ and $\nabla f(\nabla f^\*(\theta)) = \theta$.

**Theorem 4.1 (Fenchel-Young Inequality):** Given a convex function *f*, $f(x) + f^\*(\theta) \geq \langle x, \theta \rangle$.

Proof: First, $f^\*(\theta) = \sup_{x'\in Dom(f)}(\langle x', \theta \rangle - f(x'))$. Note that this quantity is $\geq \langle x, \theta \rangle - f(x)$. Therefore, $f(x) + f^\*(\theta) \geq f(x) + \langle x, \theta \rangle - f(x)$. This gives the result $f(x) + f^\*(\theta) \geq \langle x, \theta \rangle$.

# Bregman Divergence
**Definition 4.2 (Bregman Divergence):** The Bregman divergence $D_f$ between $x, y \in Dom(f)$ is defined as follows: $$D_f(x, y) = f(x) - f(y) - \langle \nabla f(y), x - y \rangle$$

- Intuition: $D_f$ represents how far off $f(x)$ is from the linear approximation gathered using the derivative and value at $y$. Note that $f(y) + \langle \nabla f(y), x - y \rangle$ is the approximation of $f(x)$.

**Examples:**
- If $f(x) = \frac{1}{2}(||x||_2)^2$, $D_f(x,y) = \frac{1}{2}(||x - y||_2)^2$.
- If $f(p) = \sum p_i\log p_i$ (the negative [entropy function](https://en.wikipedia.org/wiki/Entropy_(information_theory))), $D_f(q, p) = \sum p_i\log\frac{p_i}{q_i}$ ([KL-Divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence))

# Prob/Stats Review

**Definition 4.3 (Random Variable):** A random variable $X$ is a function on some sample space $\Omega \rightarrow \mathbb{R}$.

**Definition 4.4 (Cumulative Distribution Function):** Given a random variable $X$, cumulative distribution function (CDF) of $X$ is defined as $F(x)=Pr[X\leq x]$.

**Definition 4.5 (Probability Density Function):** Given a random variable $X$ with a differentiable CDF $F(x)$, then the probability density function (PDF) of $X$ is defined as $f(x)=F'(x)$. Note it is possible to have a random variable without a PDF (when the CDF is not differentiable).

**Definition 4.6 (Expectation):** Given a random variable $X$, we define the expectation $\mathbb{E}[X]$ as follows:
$$\mathbb{E}[X]=\int xdf=\int x f(x)dx$$ 

( $f$ is the PDF of $X$ so $df=f(x)dx$)

**Definition 4.7 (Independence):** We call two random variables $X,Y$ independent when $Pr[X\in A \wedge Y\in B]=Pr[X\in A]Pr[Y\in B]$ for all measurable $A,B \subseteq \mathbb{R}$.

Fact: When two random variables $X$ and $Y$ are independent, $E[XY]=E[X]E[Y]$