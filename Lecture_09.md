# Rademacher complexity
![Screen Shot 2023-02-07 at 7 49 05 PM](https://user-images.githubusercontent.com/27565537/217400403-11b03b01-d87d-4bee-8c0f-75d6e91c0c08.png)

# Why Rademacher complexity?
![Screen Shot 2023-02-07 at 8 01 19 PM](https://user-images.githubusercontent.com/27565537/217401901-6411c480-d36f-4c59-8a08-ce49b8e45775.png)

# Properties of Rademacher complexity?
![Screen Shot 2023-02-07 at 7 49 45 PM](https://user-images.githubusercontent.com/27565537/217400496-8371ee02-8b78-4566-ba2f-94f76ece8b0f.png)

# Proof of Massart’s Lemma
![Screen Shot 2023-02-07 at 7 53 51 PM](https://user-images.githubusercontent.com/27565537/217401017-e369d6e3-4416-43c5-bd10-64a189a18039.png)

**Proof of Talagrand's Contraction Lemma**

It is sufficient to prove for $L=1$. Define $\phi^{\prime}=\frac{1}{L} \phi$. Then, we have $R(\phi(A)) =R(L \phi^{\prime}(A))$. Use Property 1, it follows that

$$
\begin{aligned}
R(\phi(A)) &=R(L \phi^{\prime}(A))\\
&=L R(\phi^{\prime}(A)) .
\end{aligned}
$$

It is also sufficient to show for $A_1$,

$$
\begin{aligned}
& A_{1}=\{(\phi(a_{1}), a_{2}, \ldots, a_{m}): a \in A\} \\
& \phi_{1}, \phi_{2}, \ldots, \phi_{m}: \mathbb{R} \rightarrow \mathbb{R} \\
& \phi (a)= (\phi_{1} (a_{1} ), \phi_{2} (a_{2} ), \ldots, \phi_{m} (a_{m} ) ) \\
& \phi_{1}=\phi \\
& \phi_{i}=\text {Identity, } 2 \leqslant i \leqslant m
\end{aligned}
$$ 

Observe that

$$
\begin{aligned}
mR (A_{1} )&=\mathbb{E}_{\sigma} [\sup _{a\in A_{1}}\sum_{i=1}^{m} \sigma_{i} a_{i} ] \\
&=\mathbb{E}_{\sigma} [\sup _{a\in A}(\sigma_1\phi(a_1)+\sum_{i=2}^{m} \sigma_{i} a_{i} )] \\
& =\frac{1}{2} \mathbb{E} _{\sigma_{2}, \dots,\sigma_{m}}[\sup _{a\in A}(\phi (a_{1} )+\sum_{i=2}^{m} \sigma_{i} a_{i} ) +\sup _{a \in A} (-\phi (a_{1} )+\sum_{i=2}^{m} \sigma_{i} a_{i} ) ]\\
& \leqslant\frac{1}{2} \mathbb{E} _{\sigma_{2}, \dots,\sigma_{m}}[\sup _{a,a'\in A}(\phi(a_i)-\phi(a'_1)+\sum_{i=2}^{m} \sigma_{i} a_{i}+\sum_{i=2}^{m} \sigma_{i} a'_{i} ) ]
\end{aligned}
$$

Since $\phi$ is 1-Lipschitz, we have $\phi (a_{1})-\phi (a_{1}^{\prime})\leqslant a_{1}-a_{1}^{\prime}$. So, we get 

$$
\begin{aligned}
mR (A_{1} )&\leqslant \frac{1}{2} \mathbb{E}_{\sigma_{2}, \dots,\sigma_{m}} [\sup _ { a, a ^ { \prime } \in A }  (a_{1}-a_{1}^{\prime}+\sum_{i=2}^{m} \sigma_{i} a_{i}^{\prime} +\sum_{i=2}^{m} \sigma_{i} a_{i})]\\
&=\frac{1}{2}\mathbb{E}_{\sigma_{2},\dots,\sigma_{m}} [\sup _{a \in A} (a_{1}+\sum_{i=2}^{m} \sigma_{i} a_{i})+\sup _{a \in A} (-a_{1}+\sum_{i=2}^{m} \sigma_{i} a_{i})] .\\
&=\mathbb{E}_{\sigma} [\sup _{a \in A} (\sum_{i=1}^{m} \sigma_{i} a_{i})]\\
&=mR(A).
\end{aligned}
$$