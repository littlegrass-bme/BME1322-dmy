"""Tabular offline Q-learning agent for BME1322 Assignment 3."""

import random


class QLearningAgent:
    """Q-Learning Protocol v1.

    ``learn`` consumes the supplied episodes in order and performs no action
    selection. Epsilon-greedy action selection is available for online use.
    """

    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.rng = random.Random(seed)
        self.q_values = {s: {a: 0.0 for a in self.actions} for s in self.states}

    def learn(self, episodes: list, mode: str = "fixed"):
        """Update Q in the given episode/transition order, without sampling."""
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                self.update(state, action, reward, next_state, done)
        return self

    def update(self, state, action, reward, next_state, done: bool):
        old = self.get_q_value(state, action)
        future = 0.0 if done else max(self.get_q_value(next_state, a) for a in self.actions)
        target = float(reward) + self.gamma * future
        self.q_values[state][action] = (1.0 - self.alpha) * old + self.alpha * target
        return self.q_values[state][action]

    def get_q_value(self, state, action) -> float:
        return float(self.q_values[state][action])

    def get_policy(self, state):
        """Return the first maximizing action in the supplied action order."""
        return max(self.actions, key=lambda action: self.get_q_value(state, action))

    def select_action(self, state):
        """Choose an epsilon-greedy action for optional online experiments."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)

    def decay_epsilon(self):
        """Apply the configured multiplicative decay, bounded below."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon
