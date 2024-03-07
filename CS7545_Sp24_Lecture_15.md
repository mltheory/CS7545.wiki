<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 15: Online Learning</h2>
<h3 align=center> March 7, 2024 </h3>
<h4 align=center> Scribes: Zach Perlman, </h4>


# Online Learning Framework

Consider an online learning process over discrete time steps $\(t = 1, 2, \ldots, T\)$. At each time step $\(t\)$, the learner selects a decision $\(w_t \in W \subset \mathbb{R}^d\)$. Subsequently, an adversary selects a loss function $\(f_t: W \rightarrow \mathbb{R}\)$. Upon selecting $\(w_t\)$, the learner observes $\(f_t\)$ and incurs a loss $\(f_t(w_t)\)$, followed by an update to $\(w_t\)$.

## Performance Measure: Regret

The performance of the learner is measured using the concept of regret, defined as

$$
R_T = \sum_{t=1}^{T} f_t(w_t) - \sum_{t=1}^{T} f_t(w^*),
$$

where $\(w^* = \arg\min_{w \in W} \sum_{t=1}^{T} f_t(w)\)$ represents the best fixed decision in hindsight. The goal is to achieve sublinear regret, such that $\(R_T = O(\sqrt{T})\)$ or $\(O(\log T)\)$, indicating that the average regret per time step vanishes as $\(T \rightarrow \infty\)$.

# Online Convex Optimization

## Assumptions

We make the following assumptions in the context of Online Convex Optimization (OCO):

1. The decision set $\(W\)$ is convex, and for all $\(t \in \{1, 2, \ldots, T\}\)$, the loss functions $\(f_t\)$ are convex.
2. The set $\(W\)$ is bounded, i.e., for all $\(w, w' \in W\), \(\|w-w'\|_2 \leq D\)$.
3. The gradients of the loss functions are bounded, i.e., for all $\(t \in \{1, 2, \ldots, T\}\)$, and for all $\(w \in W\), \(\|\nabla f_t(w)\|_2 \leq G\)$.

# Online Gradient Descent (OGD)

In the offline (convex) optimization setting, to minimize a function $\(g(w)\)$, we iteratively update our decision based on the gradient descent rule: $\(w_{t+1} = w_t - \eta_t \nabla g(w_t)\)$. Inspired by this, in the online setting, we update the decision as

$$
w'_{t+1} = w_t - \eta \nabla f_t(w_t),
$$

and then project $\(w'_{t+1}\)$ back into the decision set \(W\) if necessary, using the projection

$$
\Pi_W(w) = \arg\min_{u \in W} \|u-w\|_2.
$$

## Lemma

Let $\(K \subset \mathbb{R}^d\)$ be a convex set, $\(w \in K\)$, and $\(z \in \mathbb{R}^d\)$ with $\(z' = \Pi_K(z)\)$ (the projection of $\(z\)$ onto $\(K\))$. Then

$$
\|z-w\| \geq \|z'-w\|.
$$

## Projected Online Gradient Descent (P-OGD)

The update rule for P-OGD is given by

$$
w_{t+1} = \Pi_W(w'_{t+1}),
$$

where $\(w'_{t+1} = w_t - \eta \nabla f_t(w_t)\)$. With $\(\eta = \frac{D}{G\sqrt{T}}\)$, the regret bound is

$$
R_T^{\text{P-OGD}} \leq GD\sqrt{T}.
$$
