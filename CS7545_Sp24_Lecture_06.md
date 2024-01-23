<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 06</h2>
<h3 align=center> January 25, 2024 </h3>
<h4 align=center> Scribes:</h4>

## Homework
1. **Graded.** Is it possible for an ERM hypothesis $\hat{h}\in \mathcal{H}$ on a set $S\subseteq \mathcal{X}$ to have $\widehat{L}_S(\hat{h})=0$ but $L(\hat{h})=1$? Why or why not? Would this be overfitting or underfitting? What is the role of the complexity of $\mathcal{H}$ in this situation?

2. **Graded.** Let $\mathcal{H}$ be a hypothesis class, $\hat{h}\in \mathcal{H}$ be an ERM hypothesis for a sample $S$, and $h^\star = \arg\inf\_{h\in\mathcal{H}} L(h)$. Show that
$$\mathbb{E}\_{S\sim\mathcal{D}^m}[\widehat{L}\_S(\hat{h})]\leq L(h^\star) \leq \mathbb{E}\_{S\sim\mathcal{D}^m}[L(\hat{h})].$$

3. **Ungraded, optional.** In fact, restricting ourselves to a hypothesis class $\mathcal{H}$ which is smaller than the set of all functions is not only convenient for analysis but provably necessary for learning. Read Section 5.1 "The No-Free-Lunch Theorem" in [Understanding Machine Learning: From Theory to Algorithms](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/copy.html) and summarize the no-free-lunch theorem and its implication in your own words. (Don't worry about the PAC-learning stuff in Corollary 5.2; just try to get the main idea.)
