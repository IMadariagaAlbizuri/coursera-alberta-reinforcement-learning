import numpy as np

class Agent:

    def __init__(self,actions):
        self.actions = actions
        self.policy_probabilities = [0.25, 0.25, 0.25, 0.25]

    def get_action_probabilities(self, state):
        return self.policy_probabilities

    def select_action(self, state):
        probabilities = self.get_action_probabilities(state)
        action = np.random.choice(self.actions, p=probabilities)
        return action