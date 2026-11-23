import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Experiment configuration
rewards = [-1, -1, 10]
discount_factors = [0, 0.5, 0.9, 0.99]

output_dir = Path("images") / "returns_and_discounting"
output_dir.mkdir(parents=True, exist_ok=True)


# Calculate return using the expanded formula
def calculate_return_expanded(rewards, gamma):

    return sum(
        gamma ** t * reward
        for t, reward in enumerate(rewards)
    )


# Calculate return using the recursive formula
def calculate_return_recursive(rewards, gamma):

    G = 0

    for reward in reversed(rewards):
        G = reward + gamma * G

    return G


# Calculate returns for each discount factor
returns = []

print("RETURNS AND DISCOUNTING")
print("-----------------------")
print(f"Reward sequence: {rewards}\n")

print(f"{'Gamma':<10}{'Expanded':<15}{'Recursive':<15}")

for gamma in discount_factors:

    expanded_return = calculate_return_expanded(rewards, gamma)
    recursive_return = calculate_return_recursive(rewards, gamma)

    returns.append(expanded_return)

    print(f"{gamma:<10}{expanded_return:<15.3f}{recursive_return:<15.3f}")

    # Check that both formulas produce the same result
    assert np.isclose(expanded_return, recursive_return)


# Calculate return from each time step
gamma = 0.9

print(f"\nRETURNS AT EACH TIME STEP (Gamma = {gamma})")
print("-------------------------------------------")

for t in range(len(rewards)):

    G = calculate_return_recursive(rewards[t:], gamma)

    print(f"G{t} = {G:.3f}")


# Plot return for each discount factor
plt.figure(figsize=(8, 5))

plt.bar(
    [str(gamma) for gamma in discount_factors],
    returns
)

plt.title("Return for Different Discount Factors")
plt.xlabel("Discount Factor (Gamma)")
plt.ylabel("Return")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "discounted_returns.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Plot how the discount factor weights future rewards
plt.figure(figsize=(8, 5))

for gamma in discount_factors:

    weights = [gamma ** t for t in range(len(rewards))]

    plt.plot(
        range(len(rewards)),
        weights,
        marker="o",
        label=f"Gamma = {gamma}"
    )

plt.title("Discount Factor and Future Reward Weights")
plt.xlabel("Reward Position")
plt.ylabel("Discount Weight")
plt.xticks(range(len(rewards)), ["R1", "R2", "R3"])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "discount_weights.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print(f"\nPlots saved in: {output_dir}")