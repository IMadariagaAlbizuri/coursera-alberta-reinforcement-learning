import numpy as np


class GridWorld:

    #THE CONSTRUCTOR
    def __init__(self):

        self.grid_size = (6, 6)

        self.start_state = (0, 0)
        self.goal_state = (5, 4)
        self.danger_states = [(1, 3), (4, 4), (2, 5)]

        self.actions = ["UP", "DOWN", "LEFT", "RIGHT"]

        self.action_directions = {
            "UP": (-1, 0),
            "DOWN": (1, 0),
            "LEFT": (0, -1),
            "RIGHT": (0, 1)
        }

        self.action_probabilities = [0.8, 0.1, 0.1]

        self.goal_reward = 10
        self.danger_reward = -10
        self.step_reward = -1

        self.current_state = self.start_state
        self.done = False

    #############################
    ### THE GRIDWORLD METHODS ###
    #############################

    #Reset the robots position
    def reset(self):
        self.current_state = self.start_state
        self.done = False
        return self.current_state

    #Get all possible robots position
    def _get_possible_directions(self, action):

        if action not in self.actions:
            raise ValueError("Invalid action selected")

        perpendicular = ["LEFT", "RIGHT"] if action in ["UP", "DOWN"] else ["UP", "DOWN"]

        return [self.action_directions[action]] + [
            self.action_directions[a] for a in perpendicular
        ]

    # Update robots next position or state
    def step(self, action):

        if self.done:
            raise ValueError("Episode has ended. Call reset()")

        direction = self._get_possible_directions(action)[
            np.random.choice(3, p=self.action_probabilities)
        ]

        self.current_state = self._get_next_state(self.current_state, direction)
        self.done = self.current_state == self.goal_state or self.current_state in self.danger_states

        return self.current_state, self._get_reward(self.current_state), self.done

    # p(s', r | s, a) -> Important for Bellman equation
    def get_transition_probabilities(self, state, action):

        transitions = {}

        for direction, probability in zip(
            self._get_possible_directions(action), self.action_probabilities
        ):
            next_state = self._get_next_state(state, direction)
            key = (next_state, self._get_reward(next_state))
            transitions[key] = transitions.get(key, 0) + probability

        return transitions

    # p(s' | s, a) 
    def get_state_transition_probabilities(self, state, action):

        probabilities = {}

        for (next_state, _), probability in self.get_transition_probabilities(state, action).items():
            probabilities[next_state] = probabilities.get(next_state, 0) + probability

        return probabilities

    # r(s, a, s')
    def get_expected_reward(self, state, action, next_state):

        transitions = {
            reward: probability
            for (s, reward), probability in self.get_transition_probabilities(state, action).items()
            if s == next_state
        }

        if not transitions:
            raise ValueError("Next state is not reachable")

        return sum(r * p for r, p in transitions.items()) / sum(transitions.values())

    def _get_next_state(self, state, direction):

        row, col = state[0] + direction[0], state[1] + direction[1]

        return (row, col) if (
            0 <= row < self.grid_size[0] and
            0 <= col < self.grid_size[1]
        ) else state

    def _get_reward(self, next_state):

        if next_state == self.goal_state:
            return self.goal_reward

        if next_state in self.danger_states:
            return self.danger_reward

        return self.step_reward