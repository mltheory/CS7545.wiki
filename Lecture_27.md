
How do we relate uniform convergence to Rademacher complexity? "Symmetrization"

**Theorem** Symmetrization 

Suppose $\mathcal{F} \subseteq {X \rightarrow \mathbb{R}}$. Then,

$$\mathbb{E}_{S \sim D^m} \sup_{f \in \mathcal{F}} L(f) - \hat{L_S(f)} \leq 2R(\mathcal{F})$$

where

$$R(y) = \mathbb{E}_{S \sim D^m} \mathbb{E}_{\sigma} \sup_{f \in \mathcal{F} \frac{1}{m} \sum_{i=1}^{m} \sigma_{i} f(x_i)$$

If $\mathcal{F} \subseteq {X \rightarrow [0,1]}$, there exists a lower bound within a $- \frac{1}{\sqrt{m}} \text{factor}$



*Proof* Refer to [Lecture 07](https://github.com/mltheory/CS7545/wiki/Lecture_07#proof-using-hoeffding)
