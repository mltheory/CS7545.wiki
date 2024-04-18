\textbf{Problem Pretext}

An application of online learning which we have not previously discussed is for solving min-max problems and in particular solving Zero-Sum games. It's a little bit surprising because you would not think about there being a connection naturally.  

\subsection{Game Theory}

Game theory generally involves trying to understand the behavior of multiple players that interact. Through a function of the actions that they take, the players receive rewards or losses (real numbers) during the game. It's a way to understand their behavior when multiple parties get loss or gain as a function of the actions of all of the parties in question. (In this analogy optimization looks at how one party can choose an action (vector) or number to minimize some function. And oftentimes, the single agent view is the standard view that we take. Game theory is more of a multi-agent view in comparison, where the gain to the players can depend on others players in the game. 

\textbf{Zero sum games}


The simplest version of this is the two player zero-sum game. Every zero-sum game can be represented by a matrix where:

\begin{itemize}
    \item a row player chooses actions from the rows of this matrix $i \in n$
    \item a column player who chooses some option of an action $j \in 1... m$
    \item $M_{ij}$ is the gain to the column player 
    \item $M_{ij}$ is also called the loss to the to the row player (so that $-M_{ij}$ is the gain to the to the row player)
\end{itemize}

This applies to lots of games; every finite action space zero-sum game is defined by a matrix and every matrix can be thought of as as representing a zero-sum game. With zero-sum games there is just one matrix because the gain of one player is the loss to another player. If 1 player gains $m_{ij}$ then the other player loses $m_{ij}$.

\textbf{Example: Rock, Paper, Scissors}

A simple example of a common zero-sum game is Rock, Paper, Scissors.

If a row player plays rock, and the column player plays scissors, rock beats scissors, so the column player lost and gets a -1. The row player's loss is -1 and his gain is 1. The column player's gain is -1 (and loss is 1). $M_{ij}$ is the gain to the column player. You can think of Rock, Paper, Scissors through the lens of the matrix by writing the payoffs.

\begin{equation}
    M=\begin{bmatrix}
        & R & P & S \\
        R & 0 &+1 & -1 \\
        P  & -1 & 0 & +1 \\
        S   & +1 & -1 & 0\\
    \end{bmatrix}\nonumber
\end{equation} \nonumber


%For rock, paper, scissors, and equals 0s on the diagonal. And now we have to do + 1 or -1 here. -1 here . Last 1 here, this 1 here.  this is R P, S, R, P S. 

If you have no information about your opponent,  the optimal strategy is to randomize your actions uniformly, meaning putting equal weight on rock paper and scissors.

Consider that a "mixed strategy" for either player is a distribution $\Vec{p} \in \Delta_n (\text{ on } \Delta_m)$. Is there a notion of optimality for both players when it comes to choosing their next strategy? We observe that if row player plays $\Vec{p} \in \Delta_n$ and the column player plays $\Vec{q} \in \Delta_m$, the expected payoff to column player  is 

\begin{equation}
    \mathbb{E}_{i \in \Delta_p, j in \Delta_q} M_{ij} = \sum_{i=1}^n \sum_{i=1}^m p_i q_i M_{ij} = p^T M q \nonumber
\end{equation} \nonumber

we can write this quantity (nested optimization) in matrix notation. We can write the following:

%This is equal to the expectation i drawn from p j, drawn from a q $M_ij$  E. Let's go back to considering ourgameplay strategy. 

\begin{equation}
    \min_{p \in \Delta_n} (\max_{q \in \Delta_m } p^TMq) \geq \max_{q \in \Delta_m } (\min_{p \in \Delta_n}  p^TMq) \nonumber 
\end{equation} \nonumber


% $\sum_{i=1}^n \sum_{j=1}^m p_i q_j m_{ij} $ which also equals $P^T M Q$. 


There's two optimizations happening. First, we optimize the inner quantity and then the outer quantity.(Because the, the optimizing the inner piece, we've sort of "committed" to some $p$ and subsequently optimize the $q$ as a function of this outcome. Thus we have that the P player is playing first in this expression. 


Now, if I wrote over here 

% MAX OVER Q \min_{} P P^T N Q, 

\begin{equation}
    \max_q \min_p p^TMq  \nonumber
\end{equation}

 \begin{equation}
    \min_p (\max_q p^TMq) = \max_q (\min_p p^TMq) \nonumber
\end{equation} 

It turns out that there is an obvious inequality here... 