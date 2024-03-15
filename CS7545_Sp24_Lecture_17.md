<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 17: Online Learning</h2>
<h3 align=center> March 14, 2024 </h3>
<h4 align=center> Scribes: Weilong Shen, 

# Recap
## Online Convex Optimization
For t = 1...T do:
1. Learner picks $w_{t}$ from convex set $W \subseteq \mathbb{R}^d$. Adversary picks convex loss $f_t: W &rarr; \mathbb{R}$.
2. Learner observes $f_t$ and suffers $f_t(w_t)$.

End for

## Regret
$$R_T(u) = \sum_{t=1}^Tf_t(w_t)-\sum_{t=1}^Tf_t(u), \forall u\in W$$

$$R_T(w^\*)= \sum_{t=1}^Tf_t(w_t)-\sum_{t=1}^Tf_t(w^\*), w^\* =argmin_{w \in W}\sum_{t=1}^Tf_t(w)$$

The two forms of regret are equivalent, as shown in the last lecture.

## Algorithm 1. Projected Online Gradient Descent (P-OGD)

$$\begin{cases} 
w_{t+1}^{\'} = w_t - \eta \cdot \nabla f_t(w_t)\\
w_{t+1} = \Pi_W[w_{t+1}^{\'}]
\end{cases}$$

### Theorem.
If $\eta = \dfrac{D}{G\sqrt{T}}$ then $R_{t}^{P-OGD} = O(DG\sqrt{T})$, where $D$ is the upper bound of the decision set and $G$ is the upper bound of the gradient.

## Algorithm 2. Follow-The-Leader (FTL)
$$w_{t+1} =argmin_{w \in W}\sum_{t=1}^Tf_i(w)$$

### Lemma: Be-The-Leader (BTL).
$$R_{T}^{FTL}\leq \sum_{t=1}^T[f_t(w_t)-f_t(w_{t+1})]$$

Good cases of the FTL algorithm include：

1. $f_1 = f_2 = ... = f_T$
2. $\Sigma_{t=1}^{T}\mathbb{1}[w_t\neq w_{t+1}]\leq O(k)$
3. Online Quadratic Optimization (OQO): $f_t(w) = \frac{1}{2}||w-z_t||_{2}^{2}$, $R_T^{FTL}=O(\log T)$

In the worst case of the FTL algorithm, $R_T^{FTL}=\Theta(T)$

# This lecture

## Algorithm 3. Follow the Regularized Leader (FTRL)

$$w_{t+1} = argmin_{w \in W} + \eta\cdot R(w)$$

where $R(w)$ is the regularization term, in many cases $R(w) = \frac{1}{2}||w||_2^2$.

We would like to analyze the algorithm by bounding its regret. First we need to do some preparation.

Assume without loss of generality that $R(w)$ is 1-strongly convex w.r.t. $||\cdot||$

**Theorem.** A differentiable function $l: W &rarr; \mathbb{R}$ is $\lambda$-strongly convex w.r.t. $||\cdot||$ if and only if:

$$\forall w, w^{'} \in W, l(w^{'})\geq l(w) + \langle \nabla l(w), w^{'} - w \rangle + \dfrac{\lambda}{2}||w^{'} - w||^2$$

**Corollary.** let $w = argmin_{w \in W}l(w)$, then:

$$\forall w^{'} \in W, l(w^{'})\geq l(w) + \dfrac{\lambda}{2}||w^{'} - w||^2$$

Then we make two assumptions. 

**Assumption 1 [Bounded Sets]**
$$\forall w, w^{'} \in W, (R(w) - R(w^{'}))\leq D_R^2$$

**Assumption 2 [Bounded Gradients]**
$$\forall w\in W, \forall t\geq 1, ||\nabla f_t(w)||_{\*}\leq G$$

where $||\cdot||$ and $||\cdot||_\*$  are dual norms.

## Theorem.
Suppose Assumptions 1 and 2 hold, then FTRL with $\eta = \dfrac{G}{D_R\sqrt{T}}$ achieves:
$$R_{T}^{FTRL} = O(D_RG\sqrt{T})$$

**Proof.** We first define a new OCO problem, which features:
$f_0(w) = \eta\cdot R(w)$, and $f_1, f_2, ..., f_T$ remain the same. We call this problem $P'$ while the original OCO problem $P$.

Apply FTL on $P'$:
$$w_{t+1} = argmin_{w \in W} \sum_{i=0}^{t}f_i(w)$$

$$= argmin_{w \in W} \sum_{i=1}^{t}f_i(w) + \eta\cdot R(w)$$
which shows us that applying FTL on $P'$ is equivalent to applying FTRL on $P$.

From the definition of regret we have:

$$R_{T}^{FTL, P^{'}} = \sum_{t=0}^{T}f_t(w_t)-\sum_{t=0}^{T}f_t(u)$$

$$= \sum_{t=1}^{T}f_t(w_t)-\sum_{t=1}^{T}f_t(u)+f_0(w_0)-f_0(u)$$

$$= R_{T}^{FTRL, P} + \eta\cdot R(w_0) - \eta\cdot R(u)$$

From the BTL Lemma we have:
$$R_{T}^{FTL, P^{'}} \leq \sum_{t=0}^{T}[f_t(w_t)-f_t(w_{t+1})]$$

Therefore,
$$R_{T}^{FTRL, P} \leq \sum_{t=0}^{T}[f_t(w_t)-f_t(w_{t+1})] - \eta\cdot [R(w_0)-R(u)]$$

The second term can be bounded by $\eta\cdot D_R^2$.

(rest of the proof to be finished by the other scribe)