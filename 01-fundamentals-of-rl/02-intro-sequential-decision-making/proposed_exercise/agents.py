""" Implementing the different agents to play in the arcades"""

import numpy as np

class Agent:

    #The constructor
    def __init__(self, n_games, initial_value=0.0, alpha=None):
        """Parameters:
            + n_game (int): Number of games available to play
            + initial_value (float): Initial estimated value for each game played.
            + alpha (float or None): Constant step size.
            If None, sampe averages are used.
        """
        self.n_games = n_games
        self.q_values = np.full(n_games, initial_value, dtype=float)
        self.action_counts = np.zeros(n_games, dtype=int)
        self.alpha = alpha

    def update(self, action, reward):
        # Update the estimated value of the selected action.
        self.action_counts[action] +=1
        n = self.action_counts[action]

        if self.alpha is None:
            step_size = 1/n
        else:
            step_size = self.alpha

        self.q_values[action] += step_size*(reward - self.q_values[action])

#Now we define the different kinds of Agents

# THE GREEDY ONE
class GreedyAgent(Agent):

    def select_action(self):
        #This class will select always the greedy action -> With the 
        best_actions = np.flatnonzero(self.q_values == np.max(self.q_values))
        return int(np.random.choice(best_actions))

# THE EPSILON GREEDY
class EpsilonGreedyAgent(GreedyAgent):

    def __init__(self, n_games, epsilon=0.1, initial_value=0.0, alpha=None):
        super().__init__(n_games, initial_value, alpha)
        self.epsilon = epsilon

    def select_action(self):
        #This case selects the greeady actions most of the time,
        #except some time that depends on the probability of epsilon.
        #In that case, it selects randomly

        if np.random.random()<self.epsilon:
            return int(np.random.randint(self.n_games))

        return super().select_action()

# THE OPTIMISTIC
class OptimisticAgent(GreedyAgent):
    #This one is like the greedyagent but with initial optimistic value
    def __init__(self, n_games, initial_value=10.0, alpha=None):
        super().__init__(n_games, initial_value, alpha)


#THE UCB AGENT      
class UCBAgent(Agent):
    #This one selects the game to play acording to the Upper Confidence Bound
    def __init__(self, n_games, c=2.0, initial_value=0, alpha=None):
        super().__init__(n_games, initial_value, alpha)
        self.c = c

    def select_action(self):
        # First we need to try every game once
        untried_games = np.flatnonzero(self.action_counts==0)

        if len(untried_games)>0:
            return int(np.random.choice(untried_games))

        total_step = np.sum(self.action_counts)

        ucb_values = self.q_values + self.c*np.sqrt(np.log(total_step)/self.action_counts)

        best_actions = np.flatnonzero(ucb_values == np.max(ucb_values))

        return int(np.random.choice(best_actions))