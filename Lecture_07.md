<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture XX</h2>
<h3 align=center> January YY, 2023 </h3>
<h4 align=center> Scribes: Hassan, Bar Alluf </h4>


# Section 1

**Theorem A**: Here is a theorem.

*Proof:* And here is a proof! $\square$

**Examples:**
 1. Here is an example
 1. Or another example
 1. One last example


**Prop**
Let $\hat h$ be an ERM hypothesis on $S$. Then,
$$ L(\hat h) - L(h^*) \le 2\sup_{h\in H} |L(h)-\hat {L}_s(h)| $$

**Proof**
$$ L(\hat h) - L(h^*) \le L(\hat h) - L(h) + \hat L_s(h^*) -  \hat{L}_s(\hat h)$$
Note that the last two terms are nonnegative because we choose the empirical error to be negative
$$ \le |L(\hat h) - \hat L_s(\hat h)| + |\hat L_s(h^*) -  \hat{L}_s(\hat h)| \\
   \le 2 \sup_{h \in H} |L(h) - \hat L_s(h)|.
$$

RHS small if $\hat L_s(h)$ are close to $L(h)$ for all $h\in H$. The following are different:
1. There exists an $M$ such that
that with probability $1-\delta$ 








