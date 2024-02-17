<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Tyler LaBonte</h4>
<h2 align=center> Notes for Lecture 12</h2>
<h3 align=center> February 22, 2024 </h3>
<h4 align=center> Scribes:</h4>

## Homework
In lecture we studied the growth function for classes of functions taking values in the set $\\{-1, 1\\}$, but the same definition applies to classes of functions taking values in the finite set $\mathcal{Y}$. In this case, $\Pi_{\mathcal{H}}(m) \leq |\mathcal{Y}|^m$ (analogous to $2^m$ in the original setup).

  1. **Graded.** Let $\mathcal{H}\_1 \subseteq \\{h : \mathcal{X} \to \mathcal{Y}\_1\\}$ and $\mathcal{H}\_2 \subseteq \\{h : \mathcal{X} \to \mathcal{Y}\_2\\}$ be function classes and let $\mathcal{H}\_3 \subseteq \\{h : \mathcal{X} \times \mathcal{X} \to \mathcal{Y}\_1 \times \mathcal{Y}\_2\\}$ such that $\mathcal{H}\_3 = \\{(h\_1,h\_2) : h_1 \in \mathcal{H}\_1, h\_2 \in \mathcal{H}\_2\\}$. Show that 
        $$\Pi\_{\mathcal{H}\_3}(m) = \Pi_{\mathcal{H}\_1}(m) \cdot \Pi\_{\mathcal{H}\_2}(m).$$

  2. **Graded.** Let $\mathcal{H}\_1 \subseteq \\{h : \mathcal{X} \to \mathcal{Y}_1\\}$ and $\mathcal{H}\_2 \subseteq \\{h : \mathcal{Y}\_1 \to \mathcal{Y}\_2\\}$ be function classes and let  $\mathcal{H}\_3 \subseteq \\{h : \mathcal{X} \to \mathcal{Y}\_2\\}$ such that $\mathcal{H}\_3 = \\{h\_2 \circ h\_1 : h\_1 \in \mathcal{H}\_1, h\_2 \in \mathcal{H}\_2\\}$. Show that 
        $$\Pi\_{\mathcal{H}\_3}(m) \leq \Pi\_{\mathcal{H}\_1}(m) \cdot \Pi\_{\mathcal{H}\_2}(m).$$