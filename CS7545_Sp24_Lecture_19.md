<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 19: Online Learning</h2>
<h3 align=center> March 28, 2024 </h3>
<h4 align=center> Scribes: Milind Nakul, Xiaotian Liu </h4>

## Recap: Prediction with Expert Advice

**Framework: [ $N$ -experts]**

For $t = 1, \ldots, T$, do:

1.  Each expert $i \in \{1, \ldots, n\}$ predicts $z_t^i \in [0,1]$

2. Learner predicts $\hat{y_t} \in [0,1]$

3. Learner suffers loss $l\left(\hat{y_t}, y_t\right)$

End-for

**Full Information**: $l\left(z^i_t, y_t\right)$ can be computed for any expert $i$ and each expert can be evaluated.

**Goal**: 
$$\text{Minimize Regret} = R_T = L_T - \min_{i \in N}L_T^i \quad \text{where} \quad L_T = \sum_{t=1}^T l\left(\hat{y_t}, y_t\right) \quad \text{and} \quad L_T^i = \sum_{t=1}^T l\left(z_t^i, y_t\right).$$

**Exponential Weights Algorithm**

Idea : Maintain cumulative loss of all the experts.

Algorithm:

For $t \in \{1, \ldots, T\}$ do:
1. Each expert predicts $z_t^i \in [0,1]$.

2. Learner will pick $$\hat{y_t} = \sum_{i=1}^N \dfrac{w_t^i}{W_t}z_t^i. \quad \text{where} \quad W_t = \sum_{i=1}^N w_t^i$$ 

This can also be interpreted as selecting the action according to the policy $\boldsymbol{p}_t = (p^1_t,\ldots,p^N_t)$ where $p^i_t = \dfrac{w_t^i}{W_t}$.

3. Submit our decision $\hat{y_t}$ and suffer a loss $l(\hat{y_t}, y)$.

4. Update weights: $$\forall i \in [N], w_{t+1}^i = w_t^i \exp(-\eta \cdot l(z_t^i, y_t))= w_1^i \cdot \exp \left( -\eta\sum_{j=1}^t l\left( z_j^i,y^t \right) \right).$$

Regret Rate:

$RT^{EW}_T = O(\sqrt{T \log{N}})$

## Hedge

**Framework: [ $N$ -experts]**

For $t = 1, \ldots, T$, do:

1. Learner picks an expert $i_t$ to follow by sampling from the distribution $\boldsymbol{p}_t\in\triangle^N$, i.e., $i_t\sim \boldsymbol{p}_t$

2. Learner observes $\boldsymbol{l}_t = (l^1_t,\ldots,l^N_t)$

End-for

$$
R_T = \sum_{t=1}^T l_t^{i_t} - \min_{i\in \{1,\ldots,N\}}\sum_{t=1}^T l^i_t
$$

Note. The second term is the cumulative loss of best expert

$$
\mathbb{E} R_T = \sum_{t=1}^T \boldsymbol{p}_t^T \boldsymbol{l}_t - \min_{i\in \{1,\ldots,N\}}\sum_{t=1}^T l^i_t
$$