<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 16: Online Learning</h2>
<h3 align=center> March 7, 2024 </h3>
<h4 align=center> Scribes: Eshani Chauk, Rajit Khanna </h4>


# Online Learning Recap
## Framework
For t = 1...T do:
1. Learner picks $w_{t}$ from convex set $W \subseteq \mathbb{R}^d$. Adversary picks convex loss $f_t: W &rarr; \mathbb{R}$.
2. Learner observes $f_t$ and suffers $f_t(w_t)$.

End for

## Assumptions 
1. Bounded Sets: $\forall w, w' \in W, ||w-w'||_2 \leq D$
2. Bounded Gradients: $\forall w \in W, \forall t \in \lbrace 1,...,T \rbrace, ||\nabla f_t(w)|| \leq G$

## Goals and Algorithms
The gal of Online Convex Optimization (OCO) is to minimize the regret $R_T$. We compare the cumulative loss of our decisions with the best loss of the decision that minimizes the cumulative loss. 

$$R_T = \sum_{t=1}^T f_t(w_t) - \sum_{t=1}^T f_t(w^*)$$

$$ w^* = \text{argmin}_{w \in W} $$