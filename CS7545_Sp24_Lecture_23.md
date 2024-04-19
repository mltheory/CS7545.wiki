Scribes: Matthew So

## Part 1: Betting

Suppose that you are horse betting across $n$ horses, with a reward of $r_i$ for the $i$-th horse. This means that if you bet \$ 1 on that horse, and the horse wins, you will receive \$ 1 $+ r_i$ dollars, but you will lose all of the money on all of your other bets.

As it turns out, the optimal betting strategy, assuming that you have perfect information about the probability that each horse will win, is to place bets proportional to the probability that each horse will win, regardless of how large the reward is. The whole proof was not covered in class, but some excerpts are below.

(Insert proof here)

This does not necessarily mean that this is the best strategy. There is always the possibility of setting aside some money to not bet. As it turns out, it is possible to still lose money over time, even using this betting strategy, depending on the rewards. Alas, there is no guarantee that you will always make money, even with perfect information.

## Part 2: The Universal Portfolio

Suppose that there are $N$ stocks that you can invest in. You want to maximize your returns over time. Let $\vec{p}_t$ be how much each stock goes up proportionally on each stock (50% down for $p_t(i)$ means -0.5 for stock $i$ on day $t$, 100% up means 1). Let $\vec{w}_t$ be how much value you have in stocks on day $t$, and let $w_t(i)$ be how much value you have in stock $i$ on day $t$. 

This means that on the $T$-th day, you have a total stock value of $\Pi_{t=1}^T (\vec{w}_t \cdot \vec{p}_t)$. 

The Constant Rebalanced Portfolio (CRP) says that based on a distribution $\vec{b}$, you should redistribute your balance of stocks every day so that the distribution of value equals $\vec{b}$. Even if a stock's price doubles and halves every term, because a stock can go up infinitely but can only go down to a total loss, CRPs are generally good.

Cover's Universal Portfolio (CUP) proposes to combine multiple CRPs. This method achieves polynomially worse performance than the best CRP, which is exponential. This means that CUP is polynomial. The difference between CUP and the best CRP worsens as the number of CRPs used increases.