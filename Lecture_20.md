<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 20</h2>
<h3 align=center> March 16, 2023 </h3>
<h4 align=center> Scribes: Sriram Yenamandra, Bo Yuan </h4>


# Announcements
* Students who were not able to act as scribes might be asked to review and edit the lecture notes utilising tools such as ChatGPT.
* In case you require extra office hours, please select your preferred time slot through the Piazza poll.
* An exam guide with practice problems will be released next week.
* A guide for the exam containing practice problems will be posted next week.
* The exam is scheduled for March 30th (Thursday) and will be held in-class. There will be a preparation session on March 28th (Tuesday).

# Lecture
## Original Experts Problem
Suppose you have $n$ friends (referred to as "experts") who make predictions on each day $t$ where $t \in \\{1, 2, \dots\\}$. On the $t^{th}$ day, the $i^{th}$ expert makes a prediction ${z_i}^t \in \\{0, 1\\}$ and you make a prediction $\hat{y}^t \in \\{0, 1\\}$.

After the experts and you make predictions on each day $t$, the environment returns the correct prediction for that day, denoted by $y^t$. The performance here is measured by the number of errors you make over time: $|\\{t: \hat{y^t} \neq y^t\\}|$

Additionally, assume that one of the experts is always correct (referred to as the "perfect expert assumption"). Without prior knowledge of who the perfect expert is, what approach would you adopt to minimize the number of errors in your predictions?

We discuss the "Halving algorithm" that guarantees that the number of errors made in the predictions is at most $\log_2{n}$ errors.

### Halving algorithm

The Halving algorithm starts by assuming all experts to be reliable and makes predictions based on a majority vote among these experts. At each step, the algorithm removes the experts who made incorrect predictions from the list of reliable experts and only considers the remaining experts for future predictions.

## Game Theory

### Von Neumann's Minimax Theorem
**Zero-sum game**

**Example: Rock-paper-scissors**

**Minimax Theorem**

**Hedge Setting**

