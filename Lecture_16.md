<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy, Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 16</h2>
<h3 align=center> March 02, 2023 </h3>
<h4 align=center> Scribes: Chaewon Park, NAME2 </h4>

# Online Learning  (cont'd)
## Recap: Online Convex Optimization
**Framework**

For t = 1, 2, ..., T do:

1. Learner picks a decision $w_t$ from a convex set $K \subset \mathbb{R}^d$.
    Simultaneously, environment chooses a convex loss function $f_t: \mathcal{K} \mapsto \mathbb{R}^d$
2. Learner observes $f_t$, suffers $f_t(w_t)$, and updates $w_t$

End For

## Performance Measure: Regret
**Definition:** For an algorithm A, the regret is

$$
Reg_T^A = \sum_{t=1}^T f_t(w_t) - \sum_{t=1}^Tf_t(w^*)
$$ 

where $$w^* = \arg \min_{w\in K}( \sum_{t=1}^Tf_t(w))$$

**Goal:** We want to design an algorithm that gives 

$$
Reg_T^A = O(T)  \text{  (e.g., $O(\sqrt{T}, O(\log T)$)}
$$

$$
\lim_{T \to \infty}\frac{1}{T}Reg_T^A = 0
$$

## More standard assumptions
1. Assumption 1: $\forall w, w' \in K, \Vert w- w'\Vert_2 \le D$ where D is a constant value. 
2. Asuumption 2: $\forall t \in [1, T], \Vert \nabla f_t(w) \Vert_2 \le G$ where G is another constant value.

# Online Gradient Descent (OGD)
$$
OGD(idea): w_{t+1} \leftarrow w_t - \eta_t\nabla f_t(w_t)
$$

## Projection Operator
**Definition:** $\forall K \subset \mathbb{R}^d, \forall w \in \mathbb{R}^d$,

$$
\Pi_K(w) = \arg\min_{y\in K} \Vert y-w\Vert_2
$$

(i.e., $\Pi_K(w)$ is the point in $K$ that is closest to $w$.)

Note: If $w$ is already in $K$, $\Pi_K(w)$ is $w$ itself.

## Lemma 1

Let $K \subset \mathbb{R}^d$ be a convext set, and $w\in K$. Then, let $z \in \mathbb{R}^d, z' = \Pi_K(z)$. Then the following inequality holds. 

$$
\Vert z-w \Vert_2 \ge \Vert z' - w\Vert_2
$$

### Proof: Coming soon

## OGD(real)

Base case: $w_1$ is any point in $K$

For t = 1, 2, ..., T do:

1. $w_{t+1}' = w_t - \eta_t \nabla f_t(w_t)$
2. $w_{t+1} = \Pi_K(w_{t+1}')$

End For

## Theorem
Suppose assumption 1&2 hold, then OGD $\eta_t = \frac{D}{G\sqrt{T}}$ achieves the following regret bound.

$$
Reg_T^{OGD} \le \frac{3}{2}GD\sqrt{T}
$$

### Proof

**Goal:** $Reg_T^{OGD} = \sum_{t=1}^T\big(f_t(w_t) - f_t(w^*\big) \le \frac{3}{2}GD\sqrt{T}$

**Proof idea:** Split this into two steps as follows.

* Step 1: $\forall r \in [1, T], f_t(w_t) - f_t(w^*) \le g(t)$

* Step 2: $Reg_T^{OGD} = \sum_{t=1}^T(g(t)) \le \frac{3}{2}GD\sqrt{T}$

**Step 1**

$\forall t \in [1, T]$,
$$
$$


# Section 1

**Theorem A**: Here is a theorem.

*Proof:* And here is a proof! $\square$

**Examples:**
 1. Here is an example
 1. Or another example
 1. One last example


**Exercise:** Can you prove that $\sqrt{2}$ is irrational?
