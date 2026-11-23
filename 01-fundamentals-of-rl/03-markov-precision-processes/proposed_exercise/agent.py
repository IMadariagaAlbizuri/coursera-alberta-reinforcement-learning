import numpy as np

class Agent:

    def __init__(self,actions):
        self.actions = actions

    def select_action(self):

        action = np.random.choice(self.actions)

        return action