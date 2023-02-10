
How do we relate uniform convergence to Rademacher complexity? "Symmetrization"

**Theorem** Symmetrization 

Suppose $\mathcal{F} \subseteq {X \rightarrow \mathbb{R}}$. Then,

$$\mathbb{E}_{S \sim D^m} \sup_{f \in \mathcal{F}} L(f) - \hat{L_S(f)} \leq 2R(\mathcal{F})$$

where

$$R(y) = \mathbb{E}_{S \sim D^m} \mathbb{E}_{\sigma} \sup_{f \in \mathcal{F} \frac{1}{m} \sum_{i=1}^{m} \sigma_{i} f(x_i)$$

If $\mathcal{F} \subseteq {X \rightarrow [0,1]}$, there exists a lower bound within a $- \frac{1}{\sqrt{m}} \text{factor}$


*Proof*

We use two key ideas:

1. Ghost Sample

We want to study $L(f) - \hat{L}_{S}(f)$, which is difficult because we do not know the true distribution of data. Replace $L(f) by \hat{L}_{S} = \mathbb{E}_{S' \sim D^m}\hat{L}_{S'}(f)$. $S'$ is called ghost sample.

2. Symmetrization

$$\mathbb{E}_{S, S'} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} (f({x'}_i) - f(x_i))] $$

$$= \mathbb{E}_{S, S', \sigma} [\sup_{f \in \mathcal{F}} \frac{1}{m} \sum_{i=1}^{m} \sigma (f({x'}_i) - f(x_i))] $$

If $\sigma_i=1$, summand does not change. If $\sigma_i=-1$, $f({x'}_i)-f(x) \rightarrow f(x_i) - f({x'}_i)$, therefore this does not change the value because of expectation over $S,S' \sim D^m$ (sum over all possibilities).

$$S = {x_1, ..., x_m}$$

$$S' = {{x'}_1, ..., {x'}_m}$$

there exists another draw 

$$S' = {x_1, ..., x_m}$$

$$S = {{x'}_1, ..., {x'}_m}$$
