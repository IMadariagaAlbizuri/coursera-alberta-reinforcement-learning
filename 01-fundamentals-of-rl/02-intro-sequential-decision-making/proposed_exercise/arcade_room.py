"""Let's run our arcade simulation!

Here we are going to compare different agents and see
how they behave when playing the arcade machines.

We will repeat the experiment several times to obtain
more reliable results and plot the results at the end.
"""

from arcade_machine import Machines
from agents import (
    GreedyAgent,
    EpsilonGreedyAgent,
    OptimisticAgent,
    UCBAgent
)

import numpy as np
import matplotlib.pyplot as plt
import os


#Create the folder to save the plots
os.makedirs("images", exist_ok=True)


#Configuration of the environment
true_means = [1.0, 1.5, 2.0, 2.5, 3.0]

n_steps = 2000
n_runs = 200
n_games = len(true_means)


#Initialize the agents
agents = {
    "Greedy": lambda: GreedyAgent(n_games=n_games),

    "Epsilon-Greedy": lambda: EpsilonGreedyAgent(
        n_games=n_games,
        epsilon=0.1
    ),

    "Optimistic": lambda: OptimisticAgent(
        n_games=n_games,
        initial_value=10.0
    ),

    "UCB": lambda: UCBAgent(
        n_games=n_games,
        c=2.0
    )
}


#Here we are going to store the results of each agent
results = {}


#Run the simulation
for name, create_agent in agents.items():

    rewards = np.zeros((n_runs, n_steps))
    action_counts = np.zeros(n_games)
    estimated_values = np.zeros((n_runs, n_games))

    for run in range(n_runs):

        #Create a new arcade and agent for each run
        arcade = Machines(true_means)
        agent = create_agent()

        for step in range(n_steps):

            action = agent.select_action()
            reward = arcade.step(action)

            agent.update(action, reward)

            rewards[run, step] = reward

        #Store the results of this run
        action_counts += agent.action_counts
        estimated_values[run] = agent.q_values

    #Calculate the average results across all runs
    average_rewards = np.mean(rewards, axis=0)
    average_reward = np.mean(average_rewards)

    results[name] = {
        "rewards": average_rewards,
        "action_counts": action_counts / n_runs,
        "estimated_values": np.mean(estimated_values, axis=0)
    }

    print(f"\n{name}")
    print(f"Average reward: {average_reward:.3f}")
    print(f"Estimated values: {results[name]['estimated_values']}")
    print(f"Action counts: {results[name]['action_counts']}")


# --------------------------------------------------
#Plot 1: Average reward over time
# --------------------------------------------------

plt.figure(figsize=(10, 5))

for name, data in results.items():

    #Calculate a moving average to make the plot easier to read
    window = 50

    smoothed_rewards = np.convolve(
        data["rewards"],
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        np.arange(window - 1, n_steps),
        smoothed_rewards,
        label=name
    )

plt.xlabel("Steps")
plt.ylabel("Average reward")
plt.title("Average Reward over Time")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("images/average_reward.png", dpi=300)
plt.show()


# --------------------------------------------------
#Plot 2: Number of times each machine is selected
# --------------------------------------------------

plt.figure(figsize=(10, 5))

x = np.arange(n_games)
width = 0.2

for i, (name, data) in enumerate(results.items()):

    plt.bar(
        x + i * width,
        data["action_counts"],
        width,
        label=name
    )

plt.xlabel("Arcade machines")
plt.ylabel("Average number of selections")
plt.title("Action Selection")
plt.xticks(x + width * 1.5, [f"Machine {i}" for i in range(n_games)])
plt.legend()
plt.grid(axis="y")
plt.tight_layout()

plt.savefig("images/action_selection.png", dpi=300)
plt.show()


# --------------------------------------------------
#Plot 3: Estimated values of each machine
# --------------------------------------------------

plt.figure(figsize=(10, 5))

for i, (name, data) in enumerate(results.items()):

    plt.bar(
        x + i * width,
        data["estimated_values"],
        width,
        label=name
    )

#Show the real mean reward of each machine
plt.plot(
    x + width * 1.5,
    true_means,
    "ko--",
    label="True values"
)

plt.xlabel("Arcade machines")
plt.ylabel("Estimated reward")
plt.title("Estimated Action Values")
plt.xticks(x + width * 1.5, [f"Machine {i}" for i in range(n_games)])
plt.legend()
plt.grid(axis="y")
plt.tight_layout()

plt.savefig("images/estimated_values.png", dpi=300)
plt.show()