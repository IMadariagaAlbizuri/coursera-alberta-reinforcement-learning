import numpy as np
import matplotlib.pyplot as plt

from grid_world import GridWorld
from agent import Agent


# Experiment configuration
gamma = 0.9
theta = 0.001

environment = GridWorld()
agent = Agent(environment.actions)

# Initialize state values
state_values = np.zeros(environment.grid_size)


# Policy evaluation using Bellman equation
while True:

    delta = 0

    for row in range(environment.grid_size[0]):
        for col in range(environment.grid_size[1]):

            state = (row, col)

            if state == environment.goal_state or state in environment.danger_states:
                continue

            old_value = state_values[state]
            new_value = 0

            probabilities = agent.get_action_probabilities(state)

            for action, action_probability in zip(environment.actions, probabilities):

                transitions = environment.get_transition_probabilities(state, action)

                for (next_state, reward), transition_probability in transitions.items():

                    new_value += action_probability * transition_probability * (
                        reward + gamma * state_values[next_state]
                    )

            state_values[state] = new_value

            delta = max(delta, abs(old_value - new_value))

    if delta < theta:
        break


# Plot state-value function
plt.figure(figsize=(8, 6))

plt.imshow(
    state_values,
    cmap="RdYlGn",
    interpolation="nearest"
)

plt.colorbar(label="State Value")

plt.title("State-Value Function - Bellman Expectation Equation")
plt.xlabel("Column")
plt.ylabel("Row")

plt.xticks(range(environment.grid_size[1]))
plt.yticks(range(environment.grid_size[0]))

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
plt.savefig("images/bellman_state_values.png", dpi=300)
plt.show()