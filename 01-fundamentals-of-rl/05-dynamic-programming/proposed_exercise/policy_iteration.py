import numpy as np
import matplotlib.pyplot as plt
import os

from grid_world import GridWorld
from agent import Agent


# Experiment configuration
gamma = 0.9
theta = 1e-6

environment = GridWorld()
agent = Agent(environment.actions)

# Reproducibility
np.random.seed(42)

# Create output directory
output_dir = "images/policy_iteration"
os.makedirs(output_dir, exist_ok=True)

# Initialize state values
state_values = np.zeros(environment.grid_size)

# Initialize a random deterministic policy
policy = {}

for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):

        state = (row, col)

        policy[state] = np.random.choice(agent.actions)

# Terminal states
terminal_states = [environment.goal_state] + environment.danger_states

# Store Policy Iteration history
value_history = []
policy_history = []


# Run Policy Iteration
iteration = 0

while True:

    iteration += 1

    # Policy Evaluation
    while True:

        delta = 0

        for row in range(environment.grid_size[0]):
            for col in range(environment.grid_size[1]):

                state = (row, col)

                if state in terminal_states:
                    continue

                old_value = state_values[state]

                action = policy[state]

                transitions = environment.get_transition_probabilities(
                    state, action
                )

                new_value = 0

                for (next_state, reward), probability in transitions.items():

                    new_value += probability * (
                        reward + gamma * state_values[next_state]
                    )

                state_values[state] = new_value

                change = abs(old_value - new_value)

                if change > delta:
                    delta = change

        if delta < theta:
            break

    # Policy Improvement
    policy_stable = True

    for row in range(environment.grid_size[0]):
        for col in range(environment.grid_size[1]):

            state = (row, col)

            if state in terminal_states:
                continue

            old_action = policy[state]

            action_values = {}

            for action in agent.actions:

                transitions = environment.get_transition_probabilities(
                    state, action
                )

                action_value = 0

                for (next_state, reward), probability in transitions.items():

                    action_value += probability * (
                        reward + gamma * state_values[next_state]
                    )

                action_values[action] = action_value

            best_action = max(action_values, key=action_values.get)

            policy[state] = best_action

            if old_action != best_action:
                policy_stable = False

    # Store values and policy after each iteration
    value_history.append(state_values.copy())
    policy_history.append(policy.copy())

    print(f"Policy Iteration {iteration} completed.")

    if policy_stable:
        break


# Print final results
print("\nPOLICY ITERATION")
print("----------------")
print(f"Iterations: {iteration}")
print(f"Discount factor: {gamma}\n")

print("Optimal State-Value Function:")

for row in range(environment.grid_size[0]):

    print(" ".join(
        f"{state_values[row, col]:7.2f}"
        for col in range(environment.grid_size[1])
    ))


# Plot evolution of state-value function
for iteration in range(len(value_history)):

    plt.figure(figsize=(8, 6))

    plt.imshow(
        value_history[iteration],
        cmap="RdYlGn",
        interpolation="nearest"
    )

    plt.colorbar(label="State Value")

    plt.title(f"State-Value Function - Iteration {iteration + 1}")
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
                f"{value_history[iteration][row, col]:.1f}",
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        f"{output_dir}/values_iteration_{iteration + 1:02d}.png",
        dpi=300
    )

    plt.close()


# Plot evolution of policies
action_arrows = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0)
}

for iteration in range(len(policy_history)):

    plt.figure(figsize=(8, 6))

    plt.xlim(-0.5, environment.grid_size[1] - 0.5)
    plt.ylim(environment.grid_size[0] - 0.5, -0.5)

    plt.xticks(range(environment.grid_size[1]))
    plt.yticks(range(environment.grid_size[0]))

    plt.grid(True)

    # Draw policy arrows
    for row in range(environment.grid_size[0]):
        for col in range(environment.grid_size[1]):

            state = (row, col)

            if state in terminal_states:
                continue

            action = policy_history[iteration][state]

            dx, dy = action_arrows[action]

            plt.arrow(
                col,
                row,
                dx * 0.3,
                dy * 0.3,
                head_width=0.12,
                head_length=0.12,
                length_includes_head=True
            )

    # Mark terminal states
    goal_row, goal_col = environment.goal_state

    plt.text(
        goal_col,
        goal_row,
        "G",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

    for danger_state in environment.danger_states:

        danger_row, danger_col = danger_state

        plt.text(
            danger_col,
            danger_row,
            "X",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold"
        )

    plt.title(f"Policy - Iteration {iteration + 1}")
    plt.xlabel("Column")
    plt.ylabel("Row")

    plt.tight_layout()

    plt.savefig(
        f"{output_dir}/policy_iteration_{iteration + 1:02d}.png",
        dpi=300
    )

    plt.close()


# Plot final state-value function and optimal policy
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# State-value function
image = axes[0].imshow(
    state_values,
    cmap="RdYlGn",
    interpolation="nearest"
)

fig.colorbar(image, ax=axes[0], label="State Value")

axes[0].set_title("Optimal State-Value Function")
axes[0].set_xlabel("Column")
axes[0].set_ylabel("Row")

axes[0].set_xticks(range(environment.grid_size[1]))
axes[0].set_yticks(range(environment.grid_size[0]))

# Display state values
for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):

        axes[0].text(
            col,
            row,
            f"{state_values[row, col]:.1f}",
            ha="center",
            va="center"
        )

# Optimal policy
axes[1].set_xlim(-0.5, environment.grid_size[1] - 0.5)
axes[1].set_ylim(environment.grid_size[0] - 0.5, -0.5)

axes[1].set_xticks(range(environment.grid_size[1]))
axes[1].set_yticks(range(environment.grid_size[0]))

axes[1].grid(True)

# Draw optimal policy arrows
for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):

        state = (row, col)

        if state in terminal_states:
            continue

        action = policy[state]

        dx, dy = action_arrows[action]

        axes[1].arrow(
            col,
            row,
            dx * 0.3,
            dy * 0.3,
            head_width=0.12,
            head_length=0.12,
            length_includes_head=True
        )

# Mark goal
goal_row, goal_col = environment.goal_state

axes[1].text(
    goal_col,
    goal_row,
    "G",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold"
)

# Mark danger states
for danger_state in environment.danger_states:

    danger_row, danger_col = danger_state

    axes[1].text(
        danger_col,
        danger_row,
        "X",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

axes[1].set_title("Optimal Policy")
axes[1].set_xlabel("Column")
axes[1].set_ylabel("Row")

plt.tight_layout()

plt.savefig(
    f"{output_dir}/final_policy.png",
    dpi=300
)

plt.show()


# Plot state-value evolution across iterations
plt.figure(figsize=(9, 6))

for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):

        state = (row, col)

        if state in terminal_states:
            continue

        values = []

        for values_iteration in value_history:

            values.append(values_iteration[state])

        plt.plot(
            range(1, len(values) + 1),
            values,
            marker="o",
            label=f"{state}"
        )

plt.title("State-Value Evolution - Policy Iteration")
plt.xlabel("Policy Iteration")
plt.ylabel("State Value")

plt.xticks(range(1, len(value_history) + 1))
plt.grid(True)
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

plt.tight_layout()

plt.savefig(
    f"{output_dir}/value_evolution.png",
    dpi=300
)

plt.show()