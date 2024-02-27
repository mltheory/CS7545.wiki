# Practice Exam 2

1. Which of the following statements is **false**? Please choose only one!
    1. If a hypothesis class has finite VC-dimension $d$, then its generalization guarantee when using an input space of dimension $n$ depends on the ratio $d/n$.
    2. If a hypothesis class has finite VC-dimension, then it must have finite Rademacher complexity.
    3. There exists a hypothesis class with infinite VC-dimension but finite Rademacher complexity.
    4. If a hypothesis class $\mathcal{H}$ has $|\mathcal{H}|<\infty$, then its Rademacher complexity is upper bounded by a constant times $\sqrt{\log |\mathcal{H}|}$ (ignoring possible other factors that do not include $|\mathcal{H}|$).

2. Which of the following statements is **true**? Please choose only one!
    1. The ERM hypothesis attains zero error on the training set.
    2. The estimation error of the ERM hypothesis $\hat{h}$ is upper bounded by a constant times a property of the hypothesis class $\mathcal{H}$ which does not involve $\hat{h}$.
    3. To minimize the generalization error, one should choose a hypothesis class $\mathcal{H}$ containing a hypothesis that attains zero error on the training set.
    4. While the estimation error of ERM is difficult to characterize, we were able to prove bounds on its approximation error.

3. Let $A\subseteq \mathbb{R}^m$ and $B\subseteq \mathbb{R}^m$. Define the Minkowski sum of $A$ and $B$ by $A+B=\\{a+b: a\in A, b\in B\\}$. Prove that $\mathfrak{R}(A+B)=\mathfrak{R}(A)+\mathfrak{R}(B)$.

4. What is the VC-dimension of *axis-aligned squares* in $\mathbb{R}^2$? An axis-aligned square is a function $h_{x, r}:\mathbb{R}^2\to \mathbb{R}$ parameterized by a lower-left corner $x=(x_1,x_2)\in \mathbb{R}^2$ and side length $r\in \mathbb{R}$, where $h_{x,r}(z)=+1$ when $z\in [x_1, x_1+r]\times [x_2, x_2+r]$ and $h_{x,r}(z)=-1$ otherwise.

5. Prove that the Sauer-Shelah lemma is tight in $\mathbb{R}$, *i.e.*, exhibit a hypothesis class $\mathcal{H}\subseteq \\{h:\mathbb{R}\to\\{-1,1\\}\\}$ and $d\in\mathbb{R}$ such that $\text{VC}(\mathcal{H})=d$ and $\Pi_\mathcal{H}(m)=\sum\limits_{i=0}^d \binom{m}{i}$. **Hint.** You can take $d=1$.

6. Let $\mathcal{F}\subseteq \\{f:\mathcal{X}\to [-1,1]\\}$ and define a loss function $\ell:\mathbb{R}\to\mathbb{R}$ by $\ell(z)=\frac{1}{2}|z|$. Set $L(f)=\mathbb{E}\_{(x,y)\sim \mathcal{D}} [\ell(y-f(x))]$ and $\widehat{L}\_S(f)=\frac{1}{m}\sum\limits_{i=1}^m \ell(y\_i-f(x\_i))$ for a set $S=\\{(x\_i,y\_i)\\}_{i=1}^m$ where $y\in\\{-1,1\\}$. Prove that $$L(f)\leq \widehat{L}\_S(f)+\mathfrak{R}(\mathcal{F})+\sqrt{\frac{\log 1/\delta}{2m}}.$$ **Hint.** First, define a class for functions $(x,y)\mapsto y-f(x)$ and compute its Rademacher complexity. Then, use the property that $\ell(\cdot)$ is a $\frac{1}{2}$-Lipschitz function.