# Online-Learning (OL)

## Recap: Statistical Learning Theory

### Goal: Minimize the generalization error:

$$ \min_{h \in \mathcal{H}} L(h) = \mathbb{E}_{(x, y) \sim D} [\ell (h(x), y)]$$

In the real world, we rarely know the true distribution that our data comes from. For this reason, we have to take a sample, 

$$S = \{ (x_i , y_i) \}_{i=1}^m \sim D^m$$ 

and minimize the empirical risk: 

$$\hat{L}(h) = \frac{1}{m} \sum_{i=1}^m \ell (h(x), y)$$

In class, we previously showed the following generalization bound for finite hypothesis classes.

**Theorem**:

$\forall h \in \mathcal{H}$ , with probability $1-\delta$,

$$L(h) - \hat{L}(h) \leq \sqrt{\frac{\log \frac{1}{\delta} + \log |\mathcal{H}| }{2m}}$$

### Limitations of the Statistical Learning Theory Framework

1. Relies on the iid assumption
The assumption that our training set is sampled iid from a unchanging underlying distribution is often not true in practice.
    - Counterexamples:
        * Distribution shift (e.g. recommendations - peoples' taste change over time)
        * Time series data (The past influences the present)
        * Adversarial environments


## Framework

## Examples

## Types of Online Learning

## Online Convex Optimization