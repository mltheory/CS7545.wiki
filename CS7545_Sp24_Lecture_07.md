<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 07</h2>
<h3 align=center> January 30, 2024 </h3>
<h4 align=center> Scribes: Adithya Vasudev, Abinav Chari</h4>

# Review: The Bayes Classifier
Define $\chi$ to be an input space, and $D$ to be a distribution on the cartesian product $\chi \times ${$-1, 1$}.

We define a **hypothesis** on this distribution as a function $h: \chi \rightarrow ${$-1, 1$}

## Homework
1. **Graded.** Is it possible for an ERM hypothesis $\hat{h}_S\in \mathcal{H}$ on a set $S\subseteq \mathcal{X}$ to have $\widehat{L}_S(\hat{h}_S)=0$ but $L(\hat{h}_S)=1$? Why or why not? Would this be overfitting or underfitting? What is the role of the complexity of $\mathcal{H}$ in this situation?

2. **Graded.** Let $\mathcal{H}$ be a hypothesis class, $\hat{h}_S\in \mathcal{H}$ be an ERM hypothesis for a sample $S$, and $h^\star \in \arg\min\_{h\in\mathcal{H}} L(h)$. Show that
$$\mathbb{E}\_{S\sim\mathcal{D}^m}[\widehat{L}\_S(\hat{h}_S)]\leq L(h^\star) \leq \mathbb{E}\_{S\sim\mathcal{D}^m}[L(\hat{h}_S)].$$

3. **Ungraded, optional.** Here are some resources if you would like to study the proof of the no-free-lunch theorem. Most sources prove a simpler version; the one from class takes a bit more work. I highly recommend [this illustrated proof](https://mlu.red/muse/52449366310.html). For a textbook version, see Section 5.1 "The No-Free-Lunch Theorem" in [Understanding Machine Learning: From Theory to Algorithms](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/copy.html). (Don't worry about the PAC-learning stuff in Corollary 5.2).
