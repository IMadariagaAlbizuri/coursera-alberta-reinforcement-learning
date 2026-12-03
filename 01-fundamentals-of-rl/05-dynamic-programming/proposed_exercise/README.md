#The Lost Robot 🤖

## Reinforcement Learning – Chapter 5: Dynamic Programming

<p align="center">
  <img src="images/gridworld.png" alt="The Lost Robot - GridWorld" width="350">
</p>

### 1. Introduction

In the previous chapter, we used the Bellman equations to evaluate a policy and find an optimal policy for our GridWorld.

Now, we will use **Dynamic Programming (DP)** to solve the same problem. DP methods use the environment's model, which means that we know the transition probabilities and rewards.

### 2. Policy Iteration

Policy Iteration alternates between evaluating the current policy and improving it.

**Policy evaluation** estimates the value function for the current policy:

$$
v_{k+1}(s) = \sum_a \pi(a|s)\sum_{s',r} p(s',r|s,a)
\left[r + \gamma v_k(s')\right]
$$

**Policy improvement** selects the action with the highest expected return according to the current value function:

$$
\pi'(s) = \arg\max_a \sum_{s',r} p(s',r|s,a)
\left[r + \gamma v_\pi(s')\right]
$$

**Tasks:**

- Implement policy evaluation using the Bellman expectation equation.
- Improve the policy greedily with respect to the current value function.
- Repeat evaluation and improvement until the policy stops changing.
- Visualize the resulting value function and policy.

### 3. Value Iteration

Value Iteration combines policy evaluation and improvement into a single update. Instead of evaluating a policy until convergence, it applies the Bellman optimality equation directly:

$$
v_{k+1}(s) = \max_a \sum_{s',r} p(s',r|s,a)
\left[r + \gamma v_k(s')\right]
$$

**Tasks:**

- Implement Value Iteration using the Bellman optimality equation.
- Stop when the value function converges.
- Extract a greedy policy from the final value function.
- Compare the result with Policy Iteration.

### 4. Asynchronous Dynamic Programming

In synchronous methods, states are updated in complete sweeps. Asynchronous methods update states in a chosen order, without waiting for a full sweep to finish.

**Tasks:**

- Implement an asynchronous version of Value Iteration.
- Choose an update order for the states.
- Compare its convergence and resulting policy with standard Value Iteration.

**Objective:** Use Dynamic Programming to find an optimal policy for the GridWorld, and compare Policy Iteration, Value Iteration, and Asynchronous Value Iteration.