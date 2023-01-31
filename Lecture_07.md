<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture XX</h2>
<h3 align=center> January YY, 2023 </h3>
<h4 align=center> Scribes: Hassan, Bar Alluf </h4>


# Section 1

**Theorem A**: Here is a theorem.

*Proof:* And here is proof! $\square$

**Examples:**
 1. Here is an example
 1. Or another example
 1. One last example


**Prop**
Let $\hat h$ be an ERM hypothesis on $S$. Then,

**Proof**
$$L(\hat h) - L(h^*) \le L(\hat h) - L(h) + \hat L_s(h^*) -  \hat{L}_s(\hat h) \\
L(\hat h) - L(h^*) \le L(\hat h) - L(h) + \hat L_s(h^*) -  \hat{L}_s(\hat h)
$$

Note that the last two terms are nonnegative because we choose the empirical error to be negative
$$ \le |L(\hat h) - \hat L_s(\hat h)| + |\hat L_s(h^*) -  \hat{L}_s(\hat h)| \\
   \le 2 \sup_{h \in H} |L(h) - \hat L_s(h)|.
$$

RHS small if $\hat L_s(h)$ are close to $L(h)$ for all $h\in H$. The following are different:
1. There exists an $M$ such that for every $h\in H$, with probability $1-\delta$, $|L(h) - \hat{L}_s(h)| \le \varepsilon$
\\ 2. There exists an $M$ such that with probability $1-\delta$, for every $h\in H$, $|L(h) - \hat{L}_s(h)| \le \varepsilon$ 
note that $|s| = m$ is the size of the data set.
The first statement follows from the central limit theory while the second statement is more sophisticated. In particular, it depends on the "complexity" of $H$. This fact stems from a particular case of uniform convergence (called uniform derivations)

A.U.C generalization bound is a one-sided $L(h) - \hat L_s(h)$ bound.

prof. Let H be a finite hypothesis class, then for any $\delta > 0$, with probability $1-\delta$ over a sample $s~D^m$. The following holds for all $H \in H$:  
$$ dd $$
$$
L(h) \le \hat L_s(h) + \sqrt{ \frac{\ln(|H|)+\ln(\delta^{-1})}{2m} }
$$
Key term: $\ln(|H|) / m$.
\\ proof. In our case, $x_i = \mathbf{1} (h(x_i) \ne y_i)$ Bounded in $[0,1]$ for all $i$. 
$$
  P[E \sum_i^n x_i - \sum_i^m x_i - \hat L_s(h)] \ge \varepsilon \le \exp\left( - \frac{2\varepsilon^2}{m} \right) 
$$
We want to connect this result to the empirical expectation so we divide this equation by $M$, this leads to
$$
  P[L(h) - \hat L_s(h) \ge \varepsilon] \ge \varepsilon \le \exp\left( -2 m \varepsilon^2 \right) 
$$
We want to quantify the failure probability
$$
pr[\esists h \in H : L(h) - \hat L_s(h) \ge \varepsilon] = pr[\bigcup_{h\in H} - \hat L_{s}(h) \ge \varepsilon] \\
\le \sum_{h \in H} pr[L(h) - \hat L_{s}(h) \ge \varepsilon] \le |H| \exp(-2m\varepsilon^2).
$$
The probability that we fail is less than or equal to $\delta$ as mentioned above. We can solve for epsilon to get
$$
  \varepsilon = \sqrt{\frac{-\ln(\delta/|H|)}{2m}} = 
$$





