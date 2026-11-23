import numpy as np
import matplotlib.pyplot as plt

from grid_world import GridWorld
from agent import Agent


# Experiment configuration
num_episodes = 1000
gamma = 0.9

environment = GridWorld()
agent = Agent(environment.actions)

# Store returns and visits for each state
returns = np.zeros(environment.grid_size)
visit_counts = np.zeros(environment.grid_size)


# Run the experiment
for episode in range(num_episodes):

    state = environment.reset()

    episode_states = []
    episode_rewards = []

    while True:

        action = agent.select_action(state)

        next_state, reward, done = environment.step(action)

        episode_states.append(state)
        episode_rewards.append(reward)

        state = next_state

        if done:
            break

    # Calculate returns
    G = 0

    for t in reversed(range(len(episode_rewards))):

        G = episode_rewards[t] + gamma * G

        state = episode_states[t]

        returns[state] += G
        visit_counts[state] += 1


# Calculate state-value estimates
state_values = np.divide(
    returns,
    visit_counts,
    out=np.zeros_like(returns),
    where=visit_counts > 0
)


# Print results
print("MONTE CARLO POLICY EVALUATION")
print("-----------------------------")
print(f"Episodes: {num_episodes}")
print(f"Discount factor: {gamma}\n")

print("Estimated State-Value Function:")

for row in range(environment.grid_size[0]):

    print(" ".join(
        f"{state_values[row, col]:7.2f}"
        for col in range(environment.grid_size[1])
    ))

# Plot state-value function
plt.figure(figsize=(8, 6))

plt.imshow(
    state_values,
    cmap="RdYlGn",
    interpolation="nearest"
)

plt.colorbar(label="State Value")

plt.title("State-Value Function - Random Policy")
plt.xlabel("Column")
plt.ylabel("Row")

plt.xticks(range(environment.grid_size[1]))
plt.yticks(range(environment.grid_size[0]))

# Display state values
for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):

        plt.text(
            col,
            row,
            f"{state_values[row, col]:.1f}",
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.savefig("images/state_value_function.png", dpi=300)
plt.show()