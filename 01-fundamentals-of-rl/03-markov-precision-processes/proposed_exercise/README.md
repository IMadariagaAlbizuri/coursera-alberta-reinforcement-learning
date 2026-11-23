# The Lost Robot 🤖
## Reinforcement Learning – Chapter 3: Finite Markov Decision Processes

<p align="center">
  <img src="images/gridworld.png" alt="The Lost Robot - GridWorld" width="350">
</p>

### 1. Introduction

Imagine a robot navigating through an unfamiliar environment. Its objective is to reach a goal while avoiding dangerous areas.

However, its movements are not always predictable. Each action has a probability of producing a different movement.

In this exercise, we will build a **GridWorld environment** and model it as a **Markov Decision Process (MDP)**.

### 2. Building the Environment

Create a 6x6 grid with the following configuration:

- **Start:** (0, 0)
- **Goal:** (5, 4)
- **Danger states:** (1, 3), (4, 4), (2, 5)
- **Actions:** UP, DOWN, LEFT, RIGHT

| Event | Reward |
|---|---:|
| Reaching the goal | +10 |
| Entering a danger state | -10 |
| Normal movement | -1 |

Movement probabilities:

- 80%: Intended direction.
- 10%: One perpendicular direction.
- 10%: The other perpendicular direction.

Reaching the goal or a danger state terminates the episode. Movements outside the grid leave the robot in its current position.

**Task:** Implement the `GridWorld` class, including `reset()`, `step(action)` and the MDP transition dynamics.

### 3. Testing the Environment

Create a simple agent that selects actions randomly and run 200 episodes.

Collect and visualize:

- Total reward per episode.
- Episode length.
- Goal and danger outcomes.
- Robot trajectories and state visitation frequency.

Calculate the average reward and episode length across all episodes.

**Objective:** Understand how states, actions, transition probabilities, rewards and discounting describe sequential decision-making in a Markov Decision Process.