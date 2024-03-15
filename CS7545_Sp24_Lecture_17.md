<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 17 Online Learning</h2>
<h3 align=center> March 14, 2024 </h3>
<h4 align=center> Scribes: Weilong Shen, 

# Recap
## Online Comvex Optimization
For t = 1...T do:
1. Learner picks $w_{t}$ from convex set $W \subseteq \mathbb{R}^d$. Adversary picks convex loss $f_t: W &rarr; \mathbb{R}$.
2. Learner observes $f_t$ and suffers $f_t(w_t)$.

End for

## Regret
$$R_T(u) = \sum_{t=1}^Tf_t(w_t)-\sum_{t=1}^Tf_t(u), \forall u\in W$$
$$R_T = \sum_{t=1}^T f_t(w_t) - \sum_{t=1}^T f_t(w^\*)$$
$$= \sum_{t=1}^Tf_t(w_t)-\sum_{t=1}^Tf_t(w^\*), w^\* =argmin_{w \in W}$$