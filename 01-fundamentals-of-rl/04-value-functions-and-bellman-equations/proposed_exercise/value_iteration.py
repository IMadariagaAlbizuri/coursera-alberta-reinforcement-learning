import numpy as np
import matplotlib.pyplot as plt

from grid_world import GridWorld


gamma = 0.9
theta = 0.001

environment = GridWorld()

state_values = np.zeros(environment.grid_size)
optimal_policy = np.empty(environment.grid_size, dtype=object)


# Value Iteration

while True:

    delta = 0

    for row in range(environment.grid_size[0]):
        for col in range(environment.grid_size[1]):

            state = (row, col)

            if state == environment.goal_state or state in environment.danger_states:
                optimal_policy[state] = None
                continue

            old_value = state_values[state]

            action_values = []

            for action in environment.actions:

                action_value = 0

                transitions = environment.get_transition_probabilities(state, action)

                for (next_state, reward), transition_probability in transitions.items():

                    action_value += transition_probability * (
                        reward + gamma * state_values[next_state]
                    )

                action_values.append(action_value)

            best_action_index = np.argmax(action_values)

            new_value = action_values[best_action_index]

            state_values[state] = new_value
            optimal_policy[state] = environment.actions[best_action_index]

            delta = max(delta, abs(old_value - new_value))

    if delta < theta:
        break


# Visualize Optimal State-Value Function

plt.figure(figsize=(8, 6))

plt.imshow(state_values, cmap="RdYlGn", origin="upper")
plt.colorbar(label="State Value")

plt.title("Optimal State-Value Function")
plt.xlabel("Column")
plt.ylabel("Row")

for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):
        plt.text(
            col, row,
            f"{state_values[row, col]:.2f}",
            ha="center",
            va="center",
            color="black"
        )

plt.savefig("images/optimal_state_values.png", dpi=300, bbox_inches="tight")
plt.show()


# Visualize Optimal Policy

action_arrows = {
    "UP": "↑",
    "DOWN": "↓",
    "LEFT": "←",
    "RIGHT": "→"
}

plt.figure(figsize=(8, 6))

plt.imshow(
    np.zeros(environment.grid_size),
    cmap="Greys",
    origin="upper",
    alpha=0.15
)

for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):

        state = (row, col)

        if state == environment.goal_state:
            plt.text(
                col, row, "G",
                ha="center", va="center",
                fontsize=16, color="green", fontweight="bold"
            )

        elif state in environment.danger_states:
            plt.text(
                col, row, "D",
                ha="center", va="center",
                fontsize=16, color="red", fontweight="bold"
            )

        else:
            action = optimal_policy[state]

            plt.text(
                col, row, action_arrows[action],
                ha="center", va="center",
                fontsize=18
            )

plt.title("Optimal Policy")
plt.xlabel("Column")
plt.ylabel("Row")

plt.xticks(range(environment.grid_size[1]))
plt.yticks(range(environment.grid_size[0]))
plt.grid()

plt.savefig("images/optimal_policy.png", dpi=300, bbox_inches="tight")
plt.show()