<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 06</h2>
<h3 align=center> January 26, 2023 </h3>
<h4 align=center> Scribes: Conner Yurkon, Jules Morata</h4>


# Statistical Learning Theory

**Definition**:

<u>Generalization</u> is the ability of a model to extrapolate to unseen data from training distribution.



**Goal**:

We want to study the link between training error and test error.



**Why should we understand generalization ?**

* To guarantee the model performance
* To guide practical research
* To better understand training dynamics
* To better understand the distribution's shift
* To guide data collection



**Work hypothesis**:

Let X be an input space, D a distribution on $X \times \lbrace -1,1 \rbrace$, and $h : X \rightarrow \lbrace -1,1\rbrace$ is a hypothesis.



**Definition**:

The <u>generalization error/risk</u> of h is $L(h) = Pr_{x,y\thicksim D}(h(x) \neq y)$.



We want to find an hypothesis $h^{\*} : X \rightarrow \lbrace -1,1\rbrace$ such that $h^{\*} = argmin_{h}(L(h))$.



**Definition**:

Let $\eta(x) = Pr(y=1|x)$.
The <u>Bayes classifier</u> is 

$$
h_{Bayes}(x) =
\begin{cases}
1\quad \text{if}\quad  \eta(x) \geq \frac{1}{2}\\
-1\quad \text{if}\quad  \eta(x) < \frac{1}{2}
\end{cases} 
$$

**Fact**:

$L_{Bayes} = min_{h}(L(h))$



**Proof**:

$$
\begin{align*}
L(h)&=Pr_{x,y \thicksim D}(h(x) \neq y)\\
&= \mathbb{E}_{x,y \thicksim D}(\mathbb{1}(h(x) \neq y))\\
&= \mathbb{E}_{x}\mathbb{E}_{y}(\mathbb{1}(h(x) \neq y))\\
&= \mathbb{E}_{x}[Pr(y=1|x)\mathbb{1}(h(x) \neq 1) + Pr(y=0|x)\mathbb{1}(h(x) = 1)]\\
&= \mathbb{E}_{x}[\eta(x)\mathbb{1}(h(x) \neq 1) + (1-\eta(x))\mathbb{1}(h(x) = 1)]
\end{align*} 
$$

To minimize the expression, we choose

$$
h(x) =
\begin{cases}
1\quad \text{if}\quad  \eta(x) \geq 1-\eta(x)\\
-1\quad \text{if}\quad  \eta(x) < 1-\eta(x)
\end{cases}
\quad i.e.\quad
h(x) =
\begin{cases}
1\quad \text{if}\quad  \eta(x) \geq \frac{1}{2}\\
-1\quad \text{if}\quad  \eta(x) < \frac{1}{2}
\end{cases}
$$

But in reality, we don't know $\eta(x)$ or $D$ and we could not compute $h$ even if we knew $D$.

**Work hypothesis**:

Let's now suppose we have $S=\lbrace (x_{i},y_{i})\rbrace_{i=1}^{m} \sim D^{m}$.

**Definition**

The <u>empirical error (or training error)</u> of $h$ on $S$ is $\hat{L}_{S}(h) = \frac{1}{m} \sum_{i=1}^{m}\mathbb{1}(h(x_{i}) \neq y_{i}$.