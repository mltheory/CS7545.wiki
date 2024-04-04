<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2024 </h1>
<h4 align=center> Instructor: Guanghui Wang </h4>
<h2 align=center> Notes for Lecture 20: Federated Learning</h2>
<h3 align=center> April 2, 2024 </h3>
<h4 align=center> Scribes: Yash Arora, Amit Singh </h4>

**Goal**: 
Federated Learning: Privacy-preserving model training in heterogeneous and distributed networks.
Distributed optimization + large-scale ML, privacy sensitive data.


There is a slideshow that is linked which gives an introduction to federated learning. We cover the FedAvg algorithm, which is the first and simplest federated learning algorithm.
**Communication Efficiency**

1. Multiple local updates; local SGD (the FedAvg algorithm)

2. Compression Techniques: sparsification and quantization. Reducing transmitted bits from the server to client. 

The focus for this lecture is on 1. 

**Minibatch SGD vs Local SGD**

Minibatch: There is 1 local update.
Local: There are $h$ local updates.

Assume there are $K$ devices. Let $N_{c, m}$ = the number of communication rounds for minibatch SGD.

SGD is strongly convex and smooth. It takes $O(1/T)$ time for 1 local device. It takes $O(1/KT)$ time for K local devices. This is known as Linear Speedup.

Local SGD: $N_{c, l}$ = the number of communication rounds for local SGD. Let $T$ = the total number of iterations. 

Then, $N_{c, l} = T/H$. 

Local SGD: $N_{c, l} = T/H$. Thus, $H * N_{c, l} = T$. 
Minibatch SGD: 1 update * $N_{c, m} = T$ => $T = N_{c}$. 

$N_{c, l} = O(T^{.5}K^{.5}) \rightarrow Õ(K) \rightarrow Õ(K^{1/2})$ or $Õ(K^{1/3})$

Õ can be thought of as a smaller approximation of O that we use to get rid of T.
"Local SGD converges fast and communicates little" (Sebastian Stich, 2019).

**Problem Setup (convex)**
1. General Form: $min_{x \in \R} f(x) \overset{\Delta}{=} \frac{1}{k} \sum_{i=1}^{k}f_{i}(x)$

4. Update weights: $$\forall i \in [N], w_{t+1}^i = w_t^i \exp(-\eta \cdot l(z_t^i, y_t))= w_1^i \cdot \exp \left( -\eta\sum_{j=1}^t l\left( z_j^i,y^t \right) \right).$$

With $w_1^i = 1$, we have $$w_{t+1}^i = \exp \left( -\eta\sum_{j=1}^t l\left( z_j^i,y^t \right) \right)$$

Regret Rate:

$RT^{EW}_T = O(\sqrt{T \log{N}})$

## Hedge

**Framework: [ $N$ -experts]**

For $t = 1, \ldots, T$, do:

1. Learner picks an expert $i_t$ to follow by sampling from the distribution $\boldsymbol{p}_t\in\triangle^N$, i.e., $i_t\sim \boldsymbol{p}_t$

2. Learner observes $\boldsymbol{l}_t = (l^1_t,\ldots,l^N_t)$

End-for

$$
R_T = \sum_{t=1}^T l_t^{i_t} - \min_{i\in N}\sum_{t=1}^T l^i_t
$$

Note. The second term above is the cumulative loss of best expert

$$
\mathbb{E} [R_T] = \sum_{t=1}^T \boldsymbol p_t^T \boldsymbol l_t - \min_{i\in N}\sum_{t=1}^T l^i_t
$$

**Algorithm: Hedge

$$p^i_t = \frac{w^i_t}{W_t}$$

$$w_{t}^i = \exp \left( -\eta\sum_{j=1}^{t-1} l^{i}_t \right)$$

$$i_t\sim\boldsymbol p_t$$

## Bandits

For $t = 1, \ldots, T$, do:

1. Learner picks an expert $i_t$ to follow by sampling from the distribution $\boldsymbol{p}_t\in\triangle^N$, i.e., $i_t\sim \boldsymbol{p}_t$

2. Adversary picks $\boldsymbol l_t = (l^1_t,\ldots,l^N_t)$

2. Learner observes $l^{i_t}_t$

End-for

Note Hedge needs full information, i.e., the whole vector $\boldsymbol l_t$ should be observed. The procedure above, however, only observes $l^{i_t}_t$ which is the loss for the selected action. Hence, to apply hedge, we need to find an estimated loss vector $\tilde{\boldsymbol{l_t}}$ by exploiting the observed loss $l^{i_t}_t$.

**Estimation Method: Importance Weighting (IW)**

$\tilde{\boldsymbol{l_t}} = (\tilde{l}^1_t,\ldots,\tilde{l}^N_t)$, where $\tilde{l}^i_t = \frac{l^{i_t}_t}{p^i_t}$ if $i=i_t$ and $\tilde{l}^i_t = 0$ if $i\neq i_t$

Property: $\tilde{\boldsymbol{l_t}}$ is the unbiased estimator of $\boldsymbol{l_t}$

Proof:

$$\mathbb E [\tilde{l}^i_t] = \mathbb P(i=i_t) \mathbb E [\tilde{l}^i_t|i=i_t] + \mathbb P(i \neq i_t) \mathbb E [\tilde{l}^i_t|i\neq i_t]$$

$$=\mathbb P(i=i_t) \mathbb E [\tilde{l}^i_t|i=i_t]$$

$$=p^i_t \frac{l^i_t}{p^i_t}$$

$$ = l^i_t$$

**Algorithm for bandits: EXP3(Hedge+IW)**

$$p^i_t = \frac{w^i_t}{W_t}$$

$$w_{t}^i = \exp \left( -\eta \tilde{L}^i_{t-1} \right)$$

$$\tilde{L}^i_{t-1} = \sum_{j=1}^{t-1} \tilde{l}^{i}_t$$

$$i_t\sim\boldsymbol p_t$$

Regret: $R^{EXP3}_T =  O(\sqrt{NT log(N)})$

Proof.

Define $\Phi(t) = -\frac{1}{\eta} \log(W_t)$,

$$\Phi(t+1)-\Phi(t) = -\frac{1}{\eta} \log(\frac{W_{t+1}}{W_{t}})$$

$$=-\frac{1}{\eta}\log(\frac{\sum_{i\in N} w^i_{t+1}}{W_t}) = =-\frac{1}{\eta}\log(\frac{\sum_{i\in N} w^i_{t}\exp(-\eta \tilde{l}^i_t)}{W_t})$$

$$=-\frac{1}{\eta}\log(\sum_{i\in N} \frac{w^i_{t}}{W_t}\exp(-\eta \tilde{l}^i_t)) = -\frac{1}{\eta}\log(\sum_{i\in N} p^i_t \exp(-\eta \tilde{l}^i_t))$$ 

$$=-\frac{1}{\eta}\log(\mathbb E_{i\sim \boldsymbol p_t}[\exp(-\eta \tilde{l}^i_t)])$$

$$\geq -\frac{1}{\eta}\log(\mathbb E_{i\sim \boldsymbol p_t}[1-\eta \tilde{l}^i_t + \frac{\eta^2 (\tilde{l}^i_t)^2}{2}])$$

$$\geq \mathbb E_{i\sim \boldsymbol p_t}[\tilde{l}^i_t - \frac{\eta}{2}(\tilde{l}^i_t)^2] $$

$$=\boldsymbol p_t^T \tilde{\boldsymbol{l_t}} - \frac{\eta}{2}\sum_{i\in N}p^i_t (\tilde{l}^i_t)^2$$

Then we get 
$$\mathbb{E} [\Phi(t+1)-\Phi(t)] \geq \boldsymbol p_t^T \boldsymbol{l_t} - \frac{\eta}{2}\sum_{i\in N}p^i_t \mathbb{E}[(\tilde{l}^i_t)^2]$$

We have
$$\mathbb{E}[(\tilde{l}^i_t)^2] = \mathbb{E}[(\tilde{l}^i_t)^2|i=i_t]\mathbb P(i=i_t) + \mathbb{E}[(\tilde{l}^i_t)^2|i\neq i_t]\mathbb P(i\neq i_t)$$

$$=(\frac{l^i_t}{p^i_t})^2 p^i_t = \frac{(l^i_t)^2}{p^i_t}$$

Combining the above two relations gives

$$\mathbb{E} [\Phi(t+1)-\Phi(t)] \geq \boldsymbol p_t^T \boldsymbol{l_t} - \frac{\eta}{2}\sum_{i\in N}p^i_t \frac{(l^i_t)^2}{p^i_t} $$

$$ = \boldsymbol p_t^T \boldsymbol{l_t} - \frac{\eta}{2}\sum_{i\in N}(l^i_t)^2$$

$$\geq \boldsymbol p_t^T \boldsymbol{l_t} - \frac{\eta}{2}N $$ (because the loss is bounded by 1)

Thereby, we get
$$\sum_{t=1}^T \mathbb E [\Phi(t+1)-\Phi(t)] \geq \sum_{t=1}^T (\boldsymbol p_t^T \boldsymbol l_t - \frac{\eta}{2}N) $$
