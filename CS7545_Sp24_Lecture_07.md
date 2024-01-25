<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 07</h2>
<h3 align=center> January 30, 2024 </h3>
<h4 align=center> Scribes:</h4>

## Homework
1. **Graded.** Is it possible for an ERM hypothesis $\hat{h}\in \mathcal{H}$ on a set $S\subseteq \mathcal{X}$ to have $\widehat{L}_S(\hat{h})=0$ but $L(\hat{h})=1$? Why or why not? Would this be overfitting or underfitting? What is the role of the complexity of $\mathcal{H}$ in this situation?

2. **Graded.** Let $\mathcal{H}$ be a hypothesis class, $\hat{h}\in \mathcal{H}$ be an ERM hypothesis for a sample $S$, and $h^\star = \arg\inf\_{h\in\mathcal{H}} L(h)$. Show that
$$\mathbb{E}\_{S\sim\mathcal{D}^m}[\widehat{L}\_S(\hat{h})]\leq L(h^\star) \leq \mathbb{E}\_{S\sim\mathcal{D}^m}[L(\hat{h})].$$

3. **Ungraded, optional.** Here are some resources if you would like to study the proof of the no-free-lunch theorem. The proof is based on the "probabilistic method", which is an extremely powerful technique from probabilistic combinatorics pioneered by the great [Paul Erdos](https://en.wikipedia.org/wiki/Paul_Erd%C5%91s). The objective of the probabilistic method is to show the existence of a particular object (in our case, a "bad" distribution upon which our algorithm fails). To do so, one proves that the _probability_ of our algorithm failing is nonzero; this implies there exists a distribution for which it fails (since it must be chosen with nonzero probability).

    a. Here are some resources on the probabilistic method. The [Wikipedia article](https://en.wikipedia.org/wiki/Probabilistic_method) is excellent as an introduction. For further reading (not required to understand the no-free-lunch theorem), the [textbook by Alon and Spencer](https://math.bme.hu/~gabor/oktatas/SztoM/AlonSpencer.ProbMethod3ed.pdf) is the classic on the subject.

    b. Here are some resources on the proof of the no-free-lunch theorem. Most sources prove a simpler version, which can be shown to imply the one from class. I highly recommend [this illustrated proof](https://mlu.red/muse/52449366310.html). For a textbook version, see Section 5.1 "The No-Free-Lunch Theorem" in [Understanding Machine Learning: From Theory to Algorithms](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/copy.html). (Don't worry about the PAC-learning stuff in Corollary 5.2).
