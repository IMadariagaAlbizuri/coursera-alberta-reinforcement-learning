"""Lets define the simulation of the enviroment!

Inside we are going to define the class Machine [It is a MultiArmBandit]
Here the class should:
    1º - receive -> An action 
    2º - return -> The corresponding reward

But important -> without revealing any information about the underlying distribution."""

import numpy as np

class Machines:

    #Constructor
    def __init__(self, true_means, std=1.0):
        """Parameters:
            + true_means (list): True mean reward of each arm.
            + std(float): Standard deviation of the reward distribution"""

        self.true_means = np.array(true_means)
        self.std = std
        self.n_game = len(true_means)

    def step(self, action):
        """The action of pulling an arcade and return the observed reward
        
            Parameters:
                + action (int): Index selecting the arcade
                + return -> Observed reward according to the Gaussian Normal Distribution"""

        if action < 0 or action >= self.n_game:
            raise ValueError("No arcade machine with that number!")

        reward = np.random.normal(
            loc=self.true_means[action],
            scale = self.std
        )

        return reward