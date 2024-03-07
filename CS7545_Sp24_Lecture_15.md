<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 15: Online Learning</h2>
<h3 align=center> March 7, 2024 </h3>
<h4 align=center> Scribes: Zach Perlman, </h4>

\title{Online Learning and Online Gradient Descent}
\author{}
\date{}
\maketitle

\section{Online Learning Framework}
Consider an online learning process over discrete time steps $t = 1, 2, \ldots, T$. At each time step $t$, the learner selects a decision $w_t \in W \subset \mathbb{R}^d$. Subsequently, an adversary selects a loss function $f_t: W \rightarrow \mathbb{R}$. Upon selecting $w_t$, the learner observes $f_t$ and incurs a loss $f_t(w_t)$, followed by an update to $w_t$.

\subsection*{Performance Measure: Regret}
The performance of the learner is measured using the concept of regret, defined as
\begin{equation}
R_T = \sum_{t=1}^{T} f_t(w_t) - \sum_{t=1}^{T} f_t(w^*),
\end{equation}
where $w^* = \arg\min_{w \in W} \sum_{t=1}^{T} f_t(w)$ represents the best fixed decision in hindsight. The goal is to achieve sublinear regret, such that $R_T = O(\sqrt{T})$ or $O(\log T)$, indicating that the average regret per time step vanishes as $T \rightarrow \infty$.

\section{Online Convex Optimization}
\subsection*{Assumptions}
We make the following assumptions in the context of Online Convex Optimization (OCO):
\begin{enumerate}
    \item The decision set $W$ is convex, and for all $t \in \{1, 2, \ldots, T\}$, the loss functions $f_t$ are convex.
    \item The set $W$ is bounded, i.e., for all $w, w' \in W$, $\|w-w'\|_2 \leq D$.
    \item The gradients of the loss functions are bounded, i.e., for all $t \in \{1, 2, \ldots, T\}$, and for all $w \in W$, $\|\nabla f_t(w)\|_2 \leq G$.
\end{enumerate}

\section{Online Gradient Descent (OGD)}
In the offline (convex) optimization setting, to minimize a function $g(w)$, we iteratively update our decision based on the gradient descent rule: $w_{t+1} = w_t - \eta_t \nabla g(w_t)$. Inspired by this, in the online setting, we update the decision as
\begin{equation}
w'_{t+1} = w_t - \eta \nabla f_t(w_t),
\end{equation}
and then project $w'_{t+1}$ back into the decision set $W$ if necessary, using the projection
\begin{equation}
\Pi_W(w) = \arg\min_{u \in W} \|u-w\|_2.
\end{equation}

\subsection*{Lemma}
Let $K \subset \mathbb{R}^d$ be a convex set, $w \in K$, and $z \in \mathbb{R}^d$ with $z' = \Pi_K(z)$ (the projection of $z$ onto $K$). Then
\begin{equation}
\|z-w\| \geq \|z'-w\|.
\end{equation}

\subsection*{Projected Online Gradient Descent (P-OGD)}
The update rule for P-OGD is given by
\begin{equation}
w_{t+1} = \Pi_W(w'_{t+1}),
\end{equation}
where $w'_{t+1} = w_t - \eta \nabla f_t(w_t)$. With $\eta = \frac{D}{G\sqrt{T}}$, the regret bound is
\begin{equation}
R_T^{\text{P-OGD}} \leq GD\sqrt{T}.
\end{equation}

\section{Proof of Regret Bound for P-OGD}
\subsection*{Goal}
We aim to demonstrate that the regret of P-OGD, denoted as $R_T^{\text{P-OGD}}$, satisfies:
\begin{equation}
R_T^{\text{P-OGD}} = \sum_{t=1}^{T} (f_t(w_t) - f_t(w^*)) \leq GD\sqrt{T}.
\end{equation}

\subsection*{Proof Outline}
The proof consists of two main steps:

\textbf{Step 1:} Show that for all $t \in \{1, 2, \ldots, T\}$, we have $f_t(w_t) - f_t(w^*) \leq m(t)$, where $m(t)$ will be defined based on the convexity of $f_t$ and the update rule of P-OGD.

\textbf{Step 2:} Demonstrate that $R_T^{\text{P-OGD}} \leq \sum_{t=1}^{T} m(t) \leq GD\sqrt{T}$.

\subsection*{Detailed Proof}
\textbf{Step 1: Convexity and Update Rule}

Given the convexity of $f_t$, for any $x, y \in W$, we have:
\begin{equation}
f(y) \geq f(x) + \langle \nabla f(x), y-x \rangle.
\end{equation}
From the P-OGD update rule, it follows that:
\begin{equation}
\nabla f_t(w_t) = \frac{1}{\eta} (w_t - w'_{t+1}).
\end{equation}
Hence, we obtain:
\begin{align}
f_t(w_t) - f_t(w^*) &\leq \langle \nabla f_t(w_t), w_t - w^* \rangle \\
&= \frac{1}{\eta} \langle w_t - w'_{t+1}, w_t - w^* \rangle \\
&= \frac{1}{2\eta} \left[ \|w_t - w'_{t+1}\|^2 + \|w_t - w^*\|^2 - \|w'_{t+1} - w^*\|^2 \right].
\end{align}

Applying the lemma and the update rule, this can be simplified to:
\begin{equation}
f_t(w_t) - f_t(w^*) \leq \frac{\eta G^2}{2} + \frac{1}{2\eta} \left( \|w_t - w^*\|^2 - \|w_{t+1} - w^*\|^2 \right) = m(t).
\end{equation}

\textbf{Step 2: Summation and Regret Bound}

Summing $m(t)$ over all $T$ steps and applying the telescoping property, we get:
\begin{align}
R_T &\leq \sum_{t=1}^{T} m(t) \\
&\leq \frac{\eta G^2 T}{2} + \frac{1}{2\eta} \left( \|w_1 - w^*\|^2 - \|w_{T+1} - w^*\|^2 \right) \\
&\leq \frac{\eta G^2 T}{2} + \frac{D^2}{2\eta}.
\end{align}

Choosing $\eta^* = D/(G\sqrt{T})$, we conclude:
\begin{equation}
R_T^{\text{P-OGD}} \leq GD\sqrt{T}.
\end{equation}

\end{document}
