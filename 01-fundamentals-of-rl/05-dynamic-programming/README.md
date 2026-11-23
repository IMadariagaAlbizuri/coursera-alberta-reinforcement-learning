# Reinforcement Learning – Chapter 5: Dynamic Programming

## Dynamic Programming (DP)

- **Dynamic Programming (DP)** is a family of algorithms used to find **optimal policies** when the environment's model is completely known as an MDP.
- The model must provide the transition and reward probabilities, $p(s',r \mid s,a)$.
- **Main limitations:**
  - DP assumes a **perfect model** of the environment.
  - It can be **computationally expensive**, especially when there are many states.
- For continuous state or action spaces, exact DP is only possible in special cases. A common approximation is to **discretize** the spaces and apply finite-state DP methods.

**Key idea:** DP uses **value functions** to organize the search for good policies. It turns Bellman equations into **update rules** that progressively improve estimates of those value functions.

The Bellman optimality equations are:

$$
v_*(s) = \max_a \sum_{s',r} p(s',r \mid s,a)
\left[r + \gamma v_*(s')\right]
$$

$$
q_*(s,a) = \sum_{s',r} p(s',r \mid s,a)
\left[r + \gamma \max_{a'} q_*(s',a')\right]
$$

## Policy Evaluation (Prediction)

- **Goal:** compute the state-value function $v_\pi$ for a given policy $\pi$.
- In other words, estimate how much return the agent can expect from each state **while following that policy**.

$$
v_\pi(s) \doteq \mathbb{E}_\pi[G_t \mid S_t=s]
$$

Using the Bellman equation:

$$
v_\pi(s) =
\sum_a \pi(a \mid s)
\sum_{s',r} p(s',r \mid s,a)
\left[r + \gamma v_\pi(s')\right]
$$

- If the environment model is known, this is a system of $|\mathcal{S}|$ **linear equations** with $|\mathcal{S}|$ unknown values (one per state).
- Instead of solving the system directly, DP usually uses an **iterative method**.
- The value function has a unique solution if $\gamma < 1$, or if termination is guaranteed from every state under $\pi$.

### Iterative policy evaluation

1. Start with an arbitrary value estimate $v_0$ (except that terminal states must have value $0$).
2. Update every state using the Bellman equation and the previous value estimates:

$$
v_{k+1}(s) =
\sum_a \pi(a \mid s)
\sum_{s',r} p(s',r \mid s,a)
\left[r + \gamma v_k(s')\right]
$$

- Repeating this update makes the estimates converge to $v_\pi$ under the conditions above.
- **Fixed point:** once $v_k = v_\pi$, another update does not change it.

**Expected update**

- For each state, replace its old value with the **expected** value of its possible one-step outcomes.
- The update considers **all possible actions, next states and rewards**, weighted by their probabilities. It does not use just one sampled transition.
- One full sweep means updating **every state once**.

### Iterative policy evaluation algorithm

**Input:** policy $\pi$  
**Parameter:** small threshold $\theta > 0$ (desired accuracy)

1. Initialize $V(s)$ arbitrarily for all states; set $V(\text{terminal})=0$.
2. Repeat:

$$
\begin{aligned}
\Delta &\leftarrow 0 \\
\text{For each } s \in \mathcal{S}: \quad
v &\leftarrow V(s) \\
V(s) &\leftarrow
\sum_a \pi(a \mid s)
\sum_{s',r}p(s',r \mid s,a)
\left[r+\gamma V(s')\right] \\
\Delta &\leftarrow \max\left(\Delta,\ |v-V(s)|\right)
\end{aligned}
$$

3. Stop when $\Delta < \theta$.

**Output:** $V \approx v_\pi$.

> The algorithm is usually implemented *in place*: values are updated as the loop visits each state, so later updates in the same sweep may use already-updated values.

## Policy Improvement

- **Goal:** use the value function of the current policy to find a better policy.
- To evaluate a different action in state $s$, imagine taking action $a$ **once**, then following the original policy $\pi$.

The value of doing this is the action-value function:

$$
q_\pi(s,a) =
\sum_{s',r} p(s',r \mid s,a)
\left[r+\gamma v_\pi(s')\right]
$$

- Compare $q_\pi(s,a)$ with $v_\pi(s)$:
  - If $q_\pi(s,a) > v_\pi(s)$, taking $a$ and then following $\pi$ is better than following $\pi$ immediately.
  - This suggests that choosing $a$ whenever state $s$ is reached will improve the policy.

### Policy improvement theorem

Let $\pi$ and $\pi'$ be deterministic policies. If

$$
q_\pi(s,\pi'(s)) \geq v_\pi(s)
\qquad \text{for every } s \in \mathcal{S},
$$

then $\pi'$ is at least as good as $\pi$:

$$
v_{\pi'}(s) \geq v_\pi(s)
\qquad \text{for every } s \in \mathcal{S}.
$$

- If the first inequality is **strict at a state**, the value of the new policy is also strictly greater there.
- **Meaning:** if the new policy always chooses an action that is at least as good as the old policy's expected value, the new policy cannot be worse.

**Proof idea**

The condition gives:

$$
v_\pi(s) \leq
\mathbb{E}_{\pi'}\left[R_{t+1}+\gamma v_\pi(S_{t+1})
\mid S_t=s\right]
$$

Apply the same inequality to each successor state and substitute repeatedly:

$$
\begin{aligned}
v_\pi(s) \leq \mathbb{E}_{\pi'}[&
R_{t+1}+\gamma R_{t+2}
+\gamma^2 R_{t+3}+\cdots]
\end{aligned}
$$

As the remaining discounted value tends to zero (under the usual discounted or episodic conditions), the right-hand side becomes the return obtained by following $\pi'$. Therefore,

$$
v_\pi(s) \leq v_{\pi'}(s).
$$

### Greedy policy improvement

A natural way to improve the policy is to choose, in every state, the action with the highest $q_\pi$:

$$
\pi'(s) = \arg\max_a q_\pi(s,a)
$$

Equivalently,

$$
\pi'(s) =
\arg\max_a
\sum_{s',r}p(s',r \mid s,a)
\left[r+\gamma v_\pi(s')\right]
$$

- This is called making the policy **greedy with respect to $v_\pi$**.
- It performs a **one-step lookahead**: it compares the immediate reward plus the estimated value of the next state.
- By the policy improvement theorem, the greedy policy is **at least as good as** the original policy.
- Repeating policy improvement eventually reaches an optimal policy.

## Policy Iteration

- **Policy iteration** alternates between two steps:
  1. **Policy evaluation:** calculate the value function $v_\pi$ for the current policy.
  2. **Policy improvement:** make the policy greedy with respect to that value function.

```mermaid
flowchart LR
    P0["Initial policy π₀"] --> E0["Evaluate: find vπ₀"]
    E0 --> I0["Improve: make policy greedy"]
    I0 --> P1["New policy π₁"]
    P1 --> E1["Evaluate: find vπ₁"]
    E1 --> I1["Improve again"]
    I1 --> P2["New policy π₂"]
    P2 --> D["... until the policy is stable"]
```

- Each improvement produces a policy that is at least as good as the previous one.
- An MDP with a finite number of states and actions has a **finite number of deterministic policies**. Therefore, policy iteration reaches an optimal policy in a finite number of improvements.

### Policy iteration algorithm

**1. Initialization**

- Choose arbitrary values $V(s)$.
- Choose an arbitrary action $\pi(s) \in \mathcal{A}(s)$ for every state.

**2. Policy evaluation**

Repeat the iterative policy evaluation updates until $\Delta < \theta$:

$$
V(s) \leftarrow
\sum_a \pi(a \mid s)
\sum_{s',r}p(s',r \mid s,a)
\left[r+\gamma V(s')\right]
$$

**3. Policy improvement**

For each state:

$$
\text{old-action} \leftarrow \pi(s)
$$

$$
\pi(s) \leftarrow
\arg\max_a \sum_{s',r}p(s',r \mid s,a)
\left[r+\gamma V(s')\right]
$$

- If no action changes in any state, the policy is **stable**: stop.
- Otherwise, return to **policy evaluation**.

**Output:** $V \approx v_*$ and $\pi \approx \pi_*$.

## Value Iteration

- **Problem with policy iteration:** policy evaluation may require many sweeps before its value function is accurate.
- We do not need to wait for complete policy evaluation. It can be **truncated** while preserving convergence.
- The simplest case performs only **one update per state** before improving the policy again. This is called **value iteration**.

The update combines policy evaluation and policy improvement:

$$
v_{k+1}(s) =
\max_a \sum_{s',r}p(s',r \mid s,a)
\left[r+\gamma v_k(s')\right]
$$

- The maximum over actions makes the update **greedy**.
- For any initial estimate $v_0$, repeated updates converge to $v_*$ under the usual conditions for a finite discounted MDP.
- This update is simply the **Bellman optimality equation turned into an update rule**.

### Value iteration algorithm

**Parameter:** small threshold $\theta > 0$

1. Initialize $V(s)$ arbitrarily; set $V(\text{terminal})=0$.
2. Repeat:

$$
\begin{aligned}
\Delta &\leftarrow 0 \\
\text{For each }s\in\mathcal{S}: \quad
v &\leftarrow V(s) \\
V(s) &\leftarrow
\max_a\sum_{s',r}p(s',r \mid s,a)
\left[r+\gamma V(s')\right] \\
\Delta &\leftarrow \max\left(\Delta,\ |v-V(s)|\right)
\end{aligned}
$$

3. Stop when $\Delta < \theta$.
4. Extract a greedy policy:

$$
\pi(s) =
\arg\max_a\sum_{s',r}p(s',r \mid s,a)
\left[r+\gamma V(s')\right]
$$

**Output:** $V \approx v_*$ and $\pi \approx \pi_*$.

### Policy iteration vs. value iteration

| | **Policy iteration** | **Value iteration** |
|---|---|---|
| Policy evaluation | Repeated until sufficiently accurate | Only one update per sweep |
| Policy improvement | Separate step after evaluation | Included in every update through $\max_a$ |
| Main idea | Evaluate, then improve | Evaluate and improve together |

- Value iteration is one example of **truncated policy iteration**.
- More generally, we can perform several policy-evaluation sweeps between improvement steps. These methods mix evaluation updates and value-iteration updates.
- For discounted finite MDPs, this class of algorithms converges to an optimal policy.

## Asynchronous Dynamic Programming

- Standard DP methods update **every state in a systematic sweep**.
- This can be too expensive when the state space is very large.
- **Asynchronous DP** updates states in place, in **any order**, without waiting for a complete sweep.

**Key properties**

- Some states may be updated several times before others are updated once.
- The update order can be chosen to focus computation where it is most useful.
- For convergence, **every state must continue to be updated**; no state can be ignored forever.

### Asynchronous value iteration

At each step $k$, select one state $s_k$ and update only that state:

$$
V(s_k) \leftarrow
\max_a\sum_{s',r}p(s',r \mid s_k,a)
\left[r+\gamma V(s')\right]
$$

- If $0 \leq \gamma < 1$, convergence to $v_*$ is guaranteed when **every state is updated infinitely often**.
- In undiscounted episodic problems, some update orders may fail to converge, so the order must be chosen carefully.
- Policy-evaluation and value-iteration updates can also be mixed asynchronously.

## Generalized Policy Iteration (GPI)

- **Policy iteration** contains two interacting processes:
  - **Policy evaluation:** make the value function consistent with the current policy.
  - **Policy improvement:** make the policy greedy with respect to the current value function.
- These processes do not need to wait for each other to finish. They can alternate at different levels of detail.

Examples:

| Method | How evaluation and improvement interact |
|---|---|
| Policy iteration | Complete policy evaluation, then improve the policy |
| Value iteration | One evaluation update between improvement steps |
| Asynchronous DP | Interleave updates, potentially one state at a time |

**Generalized Policy Iteration (GPI)** is the general idea of allowing **policy evaluation and policy improvement to interact**, regardless of how frequently each one is performed.

```mermaid
flowchart LR
    P["Policy π"] --> E["Policy evaluation"]
    E --> V["Value function V"]
    V --> I["Policy improvement"]
    I --> P
```

- Evaluation moves $V$ toward the value function of the current policy.
- Improvement moves $\pi$ toward a policy that is greedy with respect to $V$.
- Almost all RL methods can be described as GPI: they maintain a policy and a value function, and continually improve both.
- When both processes stabilize, the value function and policy are optimal.

## Efficiency of Dynamic Programming

- DP can be impractical for very large state spaces, but it is **efficient compared with searching through all possible policies**.
- Let:
  - $n$ = number of states.
  - $k$ = number of available actions per state.
- The number of deterministic policies can be as large as:

$$
k^n
$$

- DP methods require a number of computational operations that is **polynomial in the number of states and actions**.
- Therefore, DP can find an optimal policy much more efficiently than direct exhaustive policy search.
- **Linear programming** can also solve MDPs and sometimes has better worst-case guarantees, but it often becomes impractical at smaller state-space sizes than DP.

> **Main takeaway:** DP provides a systematic way to compute optimal policies when the MDP model is known. Its main practical limitations are the need for a known model and the computational cost of handling large state spaces.