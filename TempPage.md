## The original objective in your multitask paper

$$\min_{\varphi_0, \rho_t, \xi_{it}} \sum_{t=1}^{T} \sum_{i=1}^{m} \xi_{it} + \lambda_1 \sum_{t=1}^{T} \\|\rho_t\\|^2 + \lambda_2 \\|\varphi_0\\|^2$$

$$ \text{subject, for all } i \in \{1, 2, \dots, m\} \text{ and } t \in \{1, 2, \dots, T\}, \text{ to the constraints that}$$

$$y_{it}(\varphi_0 + \rho_t) \cdot x_{it} \geq 1 - \xi_{it} \quad \text{(3)}$$

$$\xi_{it} \geq 0$$

Here, $\varphi_0$ represents the "shared" parameter vector for all users, and $\rho_t$ represents the task-specific parameters for task $t$. The data is also task-specific, which is how different parameters are learned for different tasks.


## The RLHF multitask objective

If we convert this into the RLHF objective we get:

$$
\begin{align*}
\text{objective}(\varphi) = &  \mathbb{E}_{(x, y) \sim D_{\pi^{\text{RL}}_\varphi}} \left[ r_{\theta_0}(x, y) - \beta \log \frac{\pi^{\text{RL}}_{\varphi_0}(y | x)}{\pi^{\text{SFT}}(y | x)} \right] \\ 
&  + \lambda_1 \sum_{t=1}^T  \mathbb{E}_{(x, y) \sim D_{\pi^{\text{RL}}_{\rho_t}}} \left[ r_{\theta_t}(x, y) - \beta \log \frac{\pi^{\text{RL}}_{\rho_t}(y | x)}{\pi^{\text{RL}}_{\varphi_0}(y | x)} \right] \\
& + \lambda_2 \mathbb{E}_{x \sim D_{\text{pretrain}}} \left[ \log(\pi^{\text{RL}}_{\varphi_0}(x)) \right]
\end{align*}
$$

The first and third lines above make up the standard (non task-specific objective). But the second line above is the objective for task specific parameter vectors $\rho_t$. For each task (user) $t$, there is a "preference function" $r_{\theta_t}$ which measures how much a user $t$ likes the answer $y$ to the query $x$, and the RLHF algorithm now wants to maximize the expected reward according to this $r_{\theta_t}$. But, at the same time, we don't want the learned policy $\pi\^{RL}\_{\rho\_t}$ to get "too far away" from the shared policy $\pi^{\text{RL}}_{\varphi_0}$.


