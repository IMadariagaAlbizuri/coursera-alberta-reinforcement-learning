import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from grid_world import GridWorld
from agent import Agent


# Experiment configuration
num_episodes = 200

environment = GridWorld()
agent = Agent(environment.actions)

output_dir = Path("images") / "random_agent"
output_dir.mkdir(parents=True, exist_ok=True)


# Store experiment results
episode_rewards = []
episode_lengths = []
episode_outcomes = []
episode_trajectories = []

visit_counts = np.zeros(environment.grid_size)
reward_counts = np.zeros(environment.grid_size)


# Run the experiment
for episode in range(num_episodes):

    state = environment.reset()
    total_reward = 0
    steps = 0
    trajectory = [state]

    while not environment.done:

        action = agent.select_action()
        state, reward, done = environment.step(action)

        total_reward += reward
        steps += 1
        trajectory.append(state)

        visit_counts[state] += 1
        reward_counts[state] += reward

    episode_rewards.append(total_reward)
    episode_lengths.append(steps)
    episode_trajectories.append(trajectory)

    if state == environment.goal_state:
        episode_outcomes.append("Goal")
    else:
        episode_outcomes.append("Danger")


# Print results
print("EXPERIMENT RESULTS")
print("------------------")

print(f"Number of episodes: {num_episodes}")
print(f"Average reward: {np.mean(episode_rewards):.2f}")
print(f"Average episode length: {np.mean(episode_lengths):.2f}")
print(f"Goals reached: {episode_outcomes.count('Goal')}")
print(f"Danger states reached: {episode_outcomes.count('Danger')}")


# Plot total reward per episode
plt.figure(figsize=(10, 4))
plt.plot(episode_rewards)
plt.title("Total Reward per Episode")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.grid()
plt.tight_layout()
plt.savefig(output_dir / "episode_rewards.png", dpi=300, bbox_inches="tight")
plt.show()


# Plot episode length
plt.figure(figsize=(10, 4))
plt.plot(episode_lengths)
plt.title("Episode Length")
plt.xlabel("Episode")
plt.ylabel("Number of Steps")
plt.grid()
plt.tight_layout()
plt.savefig(output_dir / "episode_lengths.png", dpi=300, bbox_inches="tight")
plt.show()


# Select an episode that reached the goal
successful_episodes = [
    i for i, outcome in enumerate(episode_outcomes)
    if outcome == "Goal"
]

selected_episode = successful_episodes[0] if successful_episodes else 0
trajectory = episode_trajectories[selected_episode]


# Create the GridWorld map
grid = np.zeros(environment.grid_size)

for state in environment.danger_states:
    grid[state] = 1

grid[environment.goal_state] = 2
grid[environment.start_state] = 3


# Show the robot trajectory
fig, ax = plt.subplots(figsize=(7, 7))

ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=3)

rows = [state[0] for state in trajectory]
cols = [state[1] for state in trajectory]

ax.plot(cols, rows, marker="o", linewidth=1.5, markersize=4)

ax.scatter(cols[0], rows[0], color="blue", s=120, label="Start", zorder=3)
ax.scatter(cols[-1], rows[-1], color="black", marker="X",
           s=120, label="Final position", zorder=3)

ax.set_xticks(range(environment.grid_size[1]))
ax.set_yticks(range(environment.grid_size[0]))

ax.set_xticks(np.arange(-0.5, environment.grid_size[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, environment.grid_size[0], 1), minor=True)
ax.grid(which="minor", color="black", linewidth=1)

ax.set_title(
    f"Robot Trajectory - Episode {selected_episode + 1} "
    f"({episode_outcomes[selected_episode]})"
)
ax.set_xlabel("Column")
ax.set_ylabel("Row")
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / "robot_trajectory.png", dpi=300, bbox_inches="tight")
plt.show()


# Plot how often each state was visited
fig, ax = plt.subplots(figsize=(7, 7))

heatmap = ax.imshow(visit_counts, cmap="YlOrRd")

for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):
        ax.text(
            col, row, int(visit_counts[row, col]),
            ha="center", va="center", color="black"
        )

ax.set_xticks(range(environment.grid_size[1]))
ax.set_yticks(range(environment.grid_size[0]))

ax.set_xticks(np.arange(-0.5, environment.grid_size[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, environment.grid_size[0], 1), minor=True)
ax.grid(which="minor", color="black", linewidth=1)

ax.set_title(f"State Visitation Frequency - {num_episodes} Episodes")
ax.set_xlabel("Column")
ax.set_ylabel("Row")

plt.colorbar(heatmap, ax=ax, label="Number of visits")
plt.tight_layout()
plt.savefig(output_dir / "state_visitation_frequency.png", dpi=300, bbox_inches="tight")
plt.show()


# Calculate the average reward for each state
average_reward_per_episode = reward_counts / num_episodes

average_reward_per_visit = np.divide(
    reward_counts,
    visit_counts,
    out=np.zeros_like(reward_counts),
    where=visit_counts > 0
)


# Plot average reward per episode
fig, ax = plt.subplots(figsize=(7, 7))

heatmap = ax.imshow(average_reward_per_episode, cmap="RdYlGn")

for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):
        ax.text(
            col, row, f"{average_reward_per_episode[row, col]:.2f}",
            ha="center", va="center", color="black"
        )

ax.set_xticks(range(environment.grid_size[1]))
ax.set_yticks(range(environment.grid_size[0]))

ax.set_xticks(np.arange(-0.5, environment.grid_size[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, environment.grid_size[0], 1), minor=True)
ax.grid(which="minor", color="black", linewidth=1)

ax.set_title("Average Reward per Episode")
ax.set_xlabel("Column")
ax.set_ylabel("Row")

plt.colorbar(heatmap, ax=ax, label="Average reward per episode")
plt.tight_layout()
plt.savefig(output_dir / "average_reward_per_episode.png", dpi=300, bbox_inches="tight")
plt.show()


# Plot average reward per visit
fig, ax = plt.subplots(figsize=(7, 7))

heatmap = ax.imshow(
    np.ma.masked_where(visit_counts == 0, average_reward_per_visit),
    cmap="RdYlGn",
    vmin=-10,
    vmax=10
)

for row in range(environment.grid_size[0]):
    for col in range(environment.grid_size[1]):
        if visit_counts[row, col] > 0:
            ax.text(
                col, row, f"{average_reward_per_visit[row, col]:.2f}",
                ha="center", va="center", color="black"
            )

ax.set_xticks(range(environment.grid_size[1]))
ax.set_yticks(range(environment.grid_size[0]))

ax.set_xticks(np.arange(-0.5, environment.grid_size[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, environment.grid_size[0], 1), minor=True)
ax.grid(which="minor", color="black", linewidth=1)

ax.set_title("Average Reward per Visit")
ax.set_xlabel("Column")
ax.set_ylabel("Row")

plt.colorbar(heatmap, ax=ax, label="Average reward per visit")
plt.tight_layout()
plt.savefig(output_dir / "average_reward_per_visit.png", dpi=300, bbox_inches="tight")
plt.show()


print(f"\nPlots saved in: {output_dir}")