"""Tabular model-based RL agent for BME1322 Assignment 3."""


class ModelBasedAgent:
    """Estimate transition/reward models, then plan by value iteration."""

    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        self.gamma = float(gamma)
        self.transitions = {}
        self.rewards = {}
        self.values = {state: 0.0 for state in self.states}
        self._counts = {}
        self._reward_sums = {}
        self._nonterminal_counts = {}
        self._continuation = {}

    def learn_model(self, episodes: list):
        counts = {(s, a): {} for s in self.states for a in self.actions}
        reward_sums = {(s, a): 0.0 for s in self.states for a in self.actions}
        visits = {(s, a): 0 for s in self.states for a in self.actions}
        nonterminal_counts = {(s, a): {} for s in self.states for a in self.actions}
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                key = (state, action)
                visits[key] += 1
                reward_sums[key] += float(reward)
                next_counts = counts[key]
                next_counts[next_state] = next_counts.get(next_state, 0) + 1
                if not done:
                    continuation_counts = nonterminal_counts[key]
                    continuation_counts[next_state] = continuation_counts.get(next_state, 0) + 1

        n_states = len(self.states)
        self.transitions = {}
        self.rewards = {}
        self._continuation = {}
        for state in self.states:
            for action in self.actions:
                key = (state, action)
                n = visits[key]
                if n:
                    self.transitions[key] = {
                        next_state: count / n for next_state, count in counts[key].items()
                    }
                    self.rewards[key] = float(reward_sums[key] / n)
                    self._continuation[key] = {
                        next_state: nonterminal_counts[key].get(next_state, 0) / count
                        for next_state, count in counts[key].items()
                    }
                else:
                    # No evidence: uniform transition/reward prior, with an
                    # explicitly chosen uniform nonterminal continuation prior.
                    self.transitions[key] = {s: 1.0 / n_states for s in self.states}
                    self.rewards[key] = 0.0
                    self._continuation[key] = {s: 1.0 for s in self.states}
        self._counts = counts
        self._reward_sums = reward_sums
        self._nonterminal_counts = nonterminal_counts
        self.values = {state: 0.0 for state in self.states}
        return self

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        for _ in range(max_iterations):
            old_values = self.values
            new_values = {}
            delta = 0.0
            for state in self.states:
                best = max(
                    sum(prob * (self.get_reward(state, action) + self.gamma * self._continuation[(state, action)].get(next_state, 0.0) * old_values[next_state])
                        for next_state, prob in self.get_transition(state, action).items())
                    for action in self.actions
                )
                new_values[state] = best
                delta = max(delta, abs(best - old_values[state]))
            self.values = new_values
            if delta < theta:
                break
        return self.values

    def get_transition(self, state, action) -> dict:
        return dict(self.transitions[(state, action)])

    def get_reward(self, state, action) -> float:
        return float(self.rewards[(state, action)])

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_policy(self, state):
        best_action = self.actions[0]
        best_value = float("-inf")
        for action in self.actions:
            q = sum(
                prob * (self.get_reward(state, action) + self.gamma * self._continuation[(state, action)].get(next_state, 0.0) * self.values[next_state])
                for next_state, prob in self.get_transition(state, action).items()
            )
            if q > best_value:
                best_value = q
                best_action = action
        return best_action
