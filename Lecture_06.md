<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 06</h2>
<h3 align=center> January 26, 2023 </h3>
<h4 align=center> Scribes: Conner Yurkon, Jules Morata</h4>


# Statistical Learning Theory

**Definition**: <u>Generalization</u> is the ability of a model to extrapolate to unseen data from training distribution.

**Goal**: We want to study the link between training error and test error.

**Why should we understand generalization ?**

* To guarantee the model performance
* To guide practical research
* To better understand training dynamics
* To better understand the distribution's shift
* To guide data collection

**Work hypothesis**

Let X be an input space, D a distribution on X x {-1,1}, and $$h : X \rightarrow \lbrace -1,1\rbrace$$ is a hypothesis.

**Definition**:
The <u>generalization error/risk</u> of h is $$L(h) = Pr_{x,y\thicksim D}(h(x) \neq y)$$.

We want to find an hypothesis $$h^{\*} : X \rightarrow \lbrace -1,1\rbrace$$ such that $$h^{\*} = argmin_{h}(L(h))$$.

**Definition**
Let $$\eta(x) = Pr(y=1|x)$$.
The <u>Bayes classifier</u> is $$h_{Bayes}(x) = 
\begin{cases}
1 if $$\eta(x) \geq \frac{1}{2}$$ \\
-1 if $$\eta(x) \l \frac{1}{2}$$ 
\end{cases}
