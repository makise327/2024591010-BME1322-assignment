"""Tabular offline Q-Learning agent for BME1322 Assignment 3."""


class QLearningAgent:
    """A tabular, model-free Q-Learning agent."""

    def __init__(
        self,
        states,
        actions,
        gamma: float = 0.9,
        alpha: float = 0.5,
        epsilon: float = 0.3,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05,
        seed=None,
    ):
        self.states = list(states)
        self.actions = list(actions)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.seed = seed
        self.q_table = {
            state: {action: 0.0 for action in self.actions}
            for state in self.states
        }

    def learn(self, episodes: list, mode: str = "fixed"):
        """Apply Q-Learning updates once to every transition in data order.

        ``mode`` is retained for protocol compatibility. The offline learning
        task never samples exploratory actions here.
        """
        del mode
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                self.update(state, action, reward, next_state, done)

    def update(self, state, action, reward, next_state, done: bool):
        """Apply one tabular Q-Learning update."""
        current = self.q_table[state][action]
        if done:
            target = float(reward)
        else:
            next_values = self.q_table[next_state].values()
            target = float(reward) + self.gamma * max(next_values)
        self.q_table[state][action] = (
            (1.0 - self.alpha) * current + self.alpha * target
        )

    def get_q_value(self, state, action) -> float:
        return float(self.q_table[state][action])

    def get_policy(self, state):
        """Return the first greedy action in action-list order."""
        best_action = self.actions[0]
        best_value = self.q_table[state][best_action]
        for action in self.actions[1:]:
            value = self.q_table[state][action]
            if value > best_value:
                best_action = action
                best_value = value
        return best_action
