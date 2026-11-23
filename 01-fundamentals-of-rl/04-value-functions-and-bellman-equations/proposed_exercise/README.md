# The Lost Robot 🤖
## Reinforcement Learning – Chapter 4: Value Functions and Bellman Equations

<p align="center">
  <img src="images/gridworld.png" alt="The Lost Robot - GridWorld" width="350">
</p>

### 1. Introduction

The robot has learned how to navigate its environment, but it still makes decisions randomly.

Now, we want to answer a different question:

**How good is each state, and how can the robot find a better way to reach its goal?**

In this exercise, we will reuse the GridWorld environment from Chapter 3 to explore value functions, Bellman equations and optimal policies.

### 2. Evaluating a Policy

Start with a **random policy**, where all four actions have the same probability of being selected.

**Tasks:**

- Implement a policy that assigns probabilities to the available actions.
- Run multiple episodes using this policy.
- Estimate the state-value function $v_\pi(s)$ by averaging the returns observed after visiting each state.
- Visualize the estimated state values as a heatmap.

Use a discount factor of $\gamma = 0.9$.

### 3. The Bellman Equation

Instead of estimating state values only from experience, use the environment's transition model to calculate them.

Implement the Bellman expectation equation:

$$
v_\pi(s) =
\sum_a \pi(a|s)
\sum_{s',r} p(s',r|s,a)
\left[r+\gamma v_\pi(s')\right]
$$

**Tasks:**

- Implement an iterative policy evaluation algorithm.
- Update the value of each state using the values of its possible successor states.
- Repeat the updates until the values converge.
- Compare the results with the Monte Carlo estimates from the previous section.

### 4. Finding an Optimal Policy

Now, instead of following a random policy, we want the robot to choose actions that maximize its expected return.

Implement the Bellman optimality equation:

$$
v_*(s) =
\max_a \sum_{s',r} p(s',r|s,a)
\left[r+\gamma v_*(s')\right]
$$

**Tasks:**

- Implement Value Iteration using the environment's transition model.
- Calculate the optimal state-value function $v_*(s)$.
- Derive the optimal policy by selecting the action with the highest expected return.
- Visualize the resulting values and the robot's optimal policy.

**Objective:** Understand how value functions evaluate states, how Bellman equations recursively calculate their values, and how optimal value functions can be used to derive better policies.