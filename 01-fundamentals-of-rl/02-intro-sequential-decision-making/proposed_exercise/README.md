# The Ultimate Arcade Manager 🎮
## Reinforcement Learning – Chapter 2: Multi-Armed Bandits

<p align="center">
  <img src="images/arcade.png" alt="The Ultimate Arcade Manager" width="350">
</p>

### 1. Introduction

Imagine that you have just been hired to manage a futuristic arcade with five different reward machines. Each machine gives you a different number of points every time you play, but you don't know which one is the most profitable.

Your goal is to build an agent that learns how each machine behaves and tries to maximize the total reward collected over time.

The problem is that you cannot simply keep choosing the machine that has given you the highest reward so far. Some machines might be better than they initially appear, so you will need to balance **exploration and exploitation**.

To solve this problem, you will implement and compare several action-selection strategies from this chapter.

### 2. Setting up the Environment

The arcade contains five machines, each with its own reward distribution:

| Machine | Name | Mean Reward |
|:---:|---|---:|
| A | Space Invaders | 1.0 |
| B | Cyber Slots | 1.5 |
| C | Alien Jackpot | 2.0 |
| D | Quantum Wheel | 2.5 |
| E | Dragon's Treasure | 3.0 |

For simplicity, assume that the reward obtained from each machine follows a Gaussian distribution:

$$
R_t \sim \mathcal{N}(\mu_a, 1)
$$

where $(\mu_a)$ is the true mean reward of machine \(a\), and all machines have a standard deviation of 1.

The agent does not know these mean values. It only receives the reward after selecting a machine.

Each experiment will consist of 2,000 steps. At every step, the agent chooses one machine, receives a reward and updates its estimates.

Start by implementing a `MultiArmedBandit` class that simulates this environment. It should receive an action and return the corresponding reward, without revealing any information about the underlying distribution.

### 3. Implementing the Agents

Now that the environment is ready, it is time to implement the different strategies.

All agents should maintain an estimate $(Q(a))$ of the expected reward of each machine, together with a counter $(N(a))$ recording how many times each machine has been selected.

**3.1. Greedy Agent**

Start with the simplest approach: always select the machine with the highest estimated value.

$$
A_t=\arg\max_a Q_t(a)
$$

Initialize all estimates to zero:

$$
Q_1(a)=0
$$

If multiple machines have the same maximum estimate, choose randomly between them.

**3.2. ε-Greedy Agent**

Modify the previous agent to introduce some exploration.

Use:

$$
\varepsilon=0.1
$$

At every step:
- With probability $1-\varepsilon$, select the machine with the highest estimated value.
- With probability $\varepsilon$, select a random machine, regardless of its current estimate.

**3.3. Optimistic Initial Values**

This time, keep the greedy action-selection strategy, but change the initial estimates.

Instead of initializing them to zero, use:

$$
Q_1(a)=5
$$

The idea is to make every machine initially look more profitable than it really is. As the agent starts receiving rewards, its estimates decrease, encouraging it to try other machines.

Run the experiment and observe how optimistic initialization influences exploration, even though the agent never explicitly explores.

**3.4. Upper Confidence Bound (UCB)**

Finally, implement UCB action selection.

Unlike ε-greedy, which explores randomly, UCB takes into account both the estimated reward and the uncertainty associated with each machine.

Use:

$$
A_t=\arg\max_a\left[
Q_t(a)+c\sqrt{\frac{\ln t}{N_t(a)}}
\right]
$$

Set:

$$
c=2
$$

Remember that machines that have never been selected should be treated as potential maxima, so they get an opportunity to be explored.

### 4. First Experiment: Comparing the Strategies

Now let's put the four strategies to the test.

Run each agent for 2,000 steps and repeat the experiment 200 times. Use independent random seeds and reset both the environment and the agent before every run.

To compare their performance, calculate the following metrics:

- **Average Reward:** Average reward obtained at each time step across all runs.
- **Cumulative Reward:** Total reward collected throughout the experiment.
- **Optimal Action Percentage:** Percentage of steps in which the agent selected the machine with the highest true expected reward.

Plot the average reward and optimal action percentage over time. Also compare the final cumulative reward obtained by each strategy.

### 5. Second Experiment: The Machines Start Changing!

Just when everything seems to be working, something unexpected happens: the arcade gets an update, and the machines change their reward distributions.

At step 1,000, the mean rewards change:

| Machine | Original Mean | New Mean |
|:---:|---:|---:|
| A | 1.0 | 3.5 |
| B | 1.5 | 1.0 |
| C | 2.0 | 2.5 |
| D | 2.5 | 1.5 |
| E | 3.0 | 2.0 |

The machine that used to be the least profitable is now the best one!

This introduces a **nonstationary bandit problem**. The agent must adapt to changes instead of relying too heavily on rewards received in the past.

For this experiment, use ε-greedy with $$\varepsilon=0.1$$, and compare two different ways of updating the action-value estimates.

**Experiment A – Sample Averages**

Use the standard sample-average update:

$$
Q_{n+1}=Q_n+\frac{1}{n}(R_n-Q_n)
$$

**Experiment B – Constant Step Size**

Instead of using the sample average, use a constant step size:

$$
Q_{n+1}=Q_n+\alpha(R_n-Q_n)
$$

Set:

$$
\alpha=0.1
$$

Run both experiments using the same environment and compare their performance before and after step 1,000.

Plot the average reward and optimal action percentage over time.

### 6. A Closer Look at the Mathematics

Before finishing, let's take a closer look at some of the mathematical concepts behind these algorithms.

**6.1. Variable Step Sizes**

Consider the following step-size sequences:

$$
\alpha_n=\frac{1}{n},\qquad
\alpha_n=\frac{1}{\sqrt n},\qquad
\alpha_n=0.1
$$

For each one, check whether it satisfies the two convergence conditions:

$$
\sum_{n=1}^{\infty}\alpha_n=\infty
$$

$$
\sum_{n=1}^{\infty}\alpha_n^2<\infty
$$

**6.2. Exponential Recency-Weighted Average**

Starting from the constant step-size update:

$$
Q_{n+1}=Q_n+\alpha(R_n-Q_n)
$$

Derive the expanded expression:

$$
Q_{n+1}=(1-\alpha)^nQ_1+
\sum_{i=1}^{n}\alpha(1-\alpha)^{n-i}R_i
$$

**6.3. Understanding UCB**

Consider the following situation:

| Machine | Estimated Value | Number of Selections |
|:---:|---:|---:|
| A | 2.5 | 100 |
| B | 2.0 | 5 |

Assume:

$$
t=120,\qquad c=2
$$

Calculate the UCB score for both machines and determine which one would be selected.

### 7. Final Challenge: Improve Your Agent

Now that you have implemented and compared all four strategies, it is time to see if you can do better.

Create your own version of the agent and try to improve its performance in both stationary and nonstationary environments.

You can experiment with different values of:

- $\varepsilon$, to control exploration in ε-greedy.
- $\alpha$, to control how quickly estimates adapt.
- Initial action values, to encourage exploration from the beginning.
- $c$, to control the exploration bonus in UCB.

Try different combinations, run the experiments again and compare the results with the original agents.

**The main objective is to understand how each strategy behaves, why some approaches work better than others depending on the environment, and how the balance between exploration and exploitation affects long-term performance.**