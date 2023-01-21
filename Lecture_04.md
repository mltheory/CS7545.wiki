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