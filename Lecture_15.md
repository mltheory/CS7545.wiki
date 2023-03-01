<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 15</h2>
<h3 align=center> February 28, 2023 </h3>
<h4 align=center> Scribes: John Hill, Victor Coleman </h4>

This is the introductory lecture on Online Learning. We begin with a recap of our last topic: statistical learning theory, then introduce the topic of Online Learning. We discuss several common examples and conclude by talking about Online Convex Optimization.

# Online-Learning (OL)

## Recap: Statistical Learning Theory

**Goal: Minimize the generalization error:**

$$ \min_{h \in \mathcal{H}} L(h) = \mathbb{E}_{(x, y) \sim D} [\ell (h(x), y)]$$

In the real world, we rarely know the true distribution that our data comes from. For this reason, we have to take a sample, 

$$S = \{ (x_i , y_i) \}_{i=1}^m \sim D^m$$ 

and minimize the empirical risk: 

$$\widehat{L}(h) = \frac{1}{m} \sum_{i=1}^m \ell (h(x), y)$$

In class, we previously showed the following generalization bound for finite hypothesis classes.

**Theorem**:

$\forall h \in \mathcal{H}$ , with probability $1-\delta$,

$$L(h) - \widehat{L}(h) \leq \sqrt{\frac{\log \frac{1}{\delta} + \log |\mathcal{H}| }{2m}}$$

### Limitations of the Statistical Learning Theory Framework

1. Relies on the iid assumption
    - The assumption that our training set is sampled iid from a unchanging underlying distribution is often not true in practice.

    - Counterexamples:
        * Distribution shift (e.g. recommendations - peoples' taste change over time)
        * Time series data (The past influences the present)
        * Adversarial environments

2. Computationally inefficient (Offline)
    - Real world:
        * Data comes sequentially
    - As we get new data we would like to be able to update our model incrementally. In the offline learning framework, if we want to update our model we need to train it again from scratch using all of our data.

3. Memory inefficient
    - Since we need to re-train any new models from scratch we are required to keep all of our previous data stored in memory.

## Framework: Online Learning

```
For t = 1, 2, ..., T do:
    Learner picks a decision w_t from a set W
    Simultaneously, environment chooses a loss function f_t which maps from the decision set to the reals
    Then, learner suffer loss f_t(w_t) and then updates w_t
End For
```
**Goal: Minimize the cumulative loss**

$$\min \sum_{t=1}^T f_t(w_t)$$ 

## Examples

1. Online Linear Classification:
    * In each round $t$: 
        - Output a classifier $w_t \in \mathbb{R}^d$
        - Observe $(x_t, y_t)$, $x_t \in \mathbb{R}^d$, $y_t \in \\{ +1, -1 \\}$
        - Suffers loss $\ell (w_t ; (x_t, y_t))$ (e.g. $(w_t^\top x_t-y_t)^2=f_t(w_t)$ )
        - Note that the loss function changes over time since we observe new data in each time step.

2. Prediction with expert advice:
    * We have a finite hypothesis set $\mathcal{H} = \\{ h_1, h_2, ..., h_N \\}$.
    * In each round $t$:
        - Pick $h_t \in \mathcal{H}$
        - Observe loss vector $p_t \in [0, 1]^N$
            - Notice that we get a loss value for all of our $N$ predictors during each time step.
    * Think of the set $\mathcal{H}$ as a set of $N$ experts. During each time step we get to see the loss values for all of our experts. 
    * We can also maintain a distribution over our experts instead of picking just one.
    * Let $w_t \in \Delta^N$ (simplex) be the expert distribution. We will update our distribution over time according to the loss we observe and sample our chosen expert $h^* \sim w_t$ according to distribution $w_t$.

3. Video Recommendation:
    * Let $M = \\{ 1,2, ..., k \\}$ be a finite catalogue of videos.
    * In each round $t$:
        - We pick $i_t \in M$
        - Suffer loss $f_t(i_t)$, $f_t : M \rightarrow \mathbb{R}$
    * In the example, we only get feedback for the the video recommendation that we actually made. This differs from example two where we got feedback for every potential decision during each time step.

## Types of Online Learning

1. Feedback model: Bandit/Full-information Online Learning

2. Adversary: iid/ Oblivious/ Non-oblivious Adversary 
    - iid: Adversarial distribution is fixed in advance and we sample data iid from this distribution
    - Oblivious: Adversary can change their plan over time, but they do not have access to your past decisions.
    - Non-oblivious: Adversary can change their plan over time AND they have access to your past decisions.

3. Specific Problems:
    - Online Convex Optimization
    - Prediction with Expert Advice
    - Multi-armed Bandits (MAB), Linear Bandits

## Online Convex Optimization

* An instance of full information online learning.

**Assumption:** $W \subseteq \mathbb{R}^d$ is a convex set and $\forall t \in [T]$, $f_t \in W \rightarrow \mathbb{R}$ is convex.

**First Order Condition of Convexity:**

$\quad$ For differentiable function $f: W \rightarrow \mathbb{R}$, $f$ is convex if and only if

$$\forall x, y \in W, f(y) \geq f(x) + \nabla f(x)^\top (y-x)$$ 

The important takeaway from this theorem is there is linear bound for a convex function at every point.

* Why convexity?
    1. Many real-world problems are convex.
    2. Convexity defines a tractable case for optimization (we cannot solve optimization efficiently in general).
    3. We can use convexity as a tool for understanding why algorithms work. We often use assumptions like local convexity to understand the non-convex case.

* Performance Measure: Regret
    - Difference in between the cumulative loss between our decisions and the best possible: 
$Reg_T^A := \Sigma_{t=1}^T f_t(w_t) - \min_{w \in W} \Sigma_{t=1}^T f_t(w)$ 
    - It is an extension of excess risk:
$L(h) - \min_{h^* \in \mathcal{H}} L(h^*)$
    - It adds a benchmark to cumulative loss:
        * We want our regret to be sub-linear:
$\text{Reg}_T^A = o(T)$
        * e.g. $O(\sqrt{T})$, $O(\log T)$, etc.
    - With sub-linear regret we have:
$$\textbf{Hannon Consistency:} \lim_{T \rightarrow \infty} \frac{1}{T} Reg_{T}^A \rightarrow 0$$


 