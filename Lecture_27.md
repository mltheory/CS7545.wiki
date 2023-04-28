
<h1 align=center> CS 7545: Machine Learning Theory -- Spring 2023 </h1>
<h4 align=center> Instructor: Jacob Abernethy </h4>
<h2 align=center> Notes for Lecture 27</h2>
<h3 align=center> April 25, 2023 </h3>
<h4 align=center> Scribes: Zhaoyu Xu, Mian Wu </h4>

# Nonvacuous generalization bound for neural networks
* Insight + prediction of model behavior 
* Algorithms and regularization techniques
  1. Provable guarantees (Big O for some algorithms)
  2. Use complexity as a regularizer
* Rigorous mindset in the industry

## Review of VC-dimension of Neural Networks
let \mathcal{F} be a real-valued function class for a feedforward Neural Network with ReLU activations.
Let $u$ be the number of computation nodes (so not including inputs nodes), $w$ be the number of parameters (weights and biases), $d$ be the depth (number of layers excluding input) of the neural network, and m be the data. We have:
$\mathcal{H}=sgn \cdot y \quad f(x)=w_D \cdot \phi\left(w_{D-1} \cdot \phi(\cdots w, x)\right)$
We have the following dimensions: 

$$ V C(\mathcal{H})=O(W D \log W) \quad $$

$$ R(\mathcal{F})=O\left(\frac{1}{\sqrt{m}} 2^D \prod_{i=1}^D\left\|w_i\right\|_f\right) $$

However, both are insufficient for modern Neural Networks, reason as follows:
* Overparametrization W>>m which lead VC-dim complexity term $\sqrt \frac{VC}{m} >> 1$

*  Modern NNs can be very deep. However, Rademacher complexity is exponential in D(>>1)

* Gradient descent tends to increase $|w_i|$,  
then $\prod_{i=1}\left\|w_i\right\|_f$ could be large. We could use early stopping-> Terminate model training before SGD convergence.

**Note:** These bounds are not wrong, they are just quite loose for practical models.

*Example*: Support Vector Machine(SVM), which calculate 

![image](https://www.researchgate.net/publication/304611323/figure/fig8/AS:668377215406089@1536364954428/Classification-of-data-by-support-vector-machine-SVM.png)







