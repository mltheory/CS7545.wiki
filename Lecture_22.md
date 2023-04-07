<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 22</h2>
<h3 align=center> April 6, 2023 </h3>
<h4 align=center> Scribes: Akash Harapanahalli, Hongjian Lan </h4>


# Start of Lecture
## Popular Topics
1. Theory for deep learning (21 votes)
2. Reinforcement Learning (18 votes)
3. Game Theory / Minimax (16 votes)

We're going to do Theory for deep learning and game theory/minimax, because setting up Reinforcement Learning will take too long to be able to discuss anything else.

## Project Discussion

# Solving Zero Sum Games

A **Nash Equilibrium** for a zero-sum game with payoff matrix $M\in\mathbb{R}^{n\times m}$ is a pair $(\hat{p}\in\Delta_n,\hat{q}\in\Delta_m)$ where
$$p^T M \hat{q} \geq \hat{p}^T M \hat{q} \geq \hat{p}^T M q.$$

Small Aside: sometimes non-zero-sum games can be richer in describing a game. Turns out, Von-Neumann's proof for the minimax theorem follows for non-zero-sum games (shown by Nash). We may go into non-zero-sum games in a future lesson (teaser: you need two matrices to describe the reward for each player separately).

For a particular player, the Nash equilibrium is not always optimal when the other player does *not* play the Nash equilibium. For example, in rock/paper/scissors, if one player chooses rock/paper with probability $0.5$, the best strategy for the other player is to choose paper with probability $1$. More precicely: "If you want the best in the worst case, play the Nash equilibrium".

Another thing to note is that the Nash equilibrium may not be unique.

