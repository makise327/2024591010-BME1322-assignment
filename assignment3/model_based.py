"""Model-based agent for BME1322 Assignment 3.

The agent estimates a tabular transition and reward model from experience,
then performs synchronous value iteration on the estimated model.
"""

from collections import defaultdict


class ModelBasedAgent:
    """Learn an MDP model with counts, then plan with value iteration."""

    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        self.gamma = float(gamma)
        self.seed = seed

        self.values = {state: 0.0 for state in self.states}
        self.q_values = {
            state: {action: 0.0 for action in self.actions}
            for state in self.states
        }
        self.policy = {
            state: (self.actions[0] if self.actions else None)
            for state in self.states
        }

        self._counts = {}
        self._state_action_visits = {}
        self._reward_sums = {}
        self._reward_counts = {}

    def learn_model(self, episodes: list):
        """Estimate P(s'|s,a) and R(s,a) from a list of episodes."""
        self._counts = {}
        self._state_action_visits = {}
        self._reward_sums = {}
        self._reward_counts = {}

        known_states = set(self.states)
        for episode in episodes:
            for transition in episode:
                state, action, reward, next_state, _done = transition
                if state not in known_states or action not in self.actions:
                    continue

                key = (state, action)
                counts = self._counts.setdefault(key, defaultdict(int))
                if next_state in known_states:
                    counts[next_state] += 1
                self._state_action_visits[key] = (
                    self._state_action_visits.get(key, 0) + 1
                )
                self._reward_sums[key] = self._reward_sums.get(key, 0.0) + float(
                    reward
                )
                self._reward_counts[key] = self._reward_counts.get(key, 0) + 1

        # A new model invalidates values computed from an older model.
        self.values = {state: 0.0 for state in self.states}
        self.q_values = {
            state: {action: 0.0 for action in self.actions}
            for state in self.states
        }
        self.policy = {
            state: (self.actions[0] if self.actions else None)
            for state in self.states
        }

    def get_transition(self, state, action) -> dict:
        """Return the estimated next-state distribution for (state, action)."""
        counts = self._counts.get((state, action))
        total = self._state_action_visits.get((state, action), 0)
        if not counts or total == 0:
            if not self.states:
                return {}
            probability = 1.0 / len(self.states)
            return {next_state: probability for next_state in self.states}

        return {
            next_state: count / total
            for next_state, count in counts.items()
        }

    def get_reward(self, state, action) -> float:
        """Return the sample-mean reward estimate for (state, action)."""
        count = self._reward_counts.get((state, action), 0)
        if count == 0:
            return 0.0
        return float(self._reward_sums[(state, action)] / count)

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        """Run synchronous Bellman value iteration until convergence."""
        if not self.states or not self.actions:
            self.policy = {state: None for state in self.states}
            return {"iterations": 0, "delta": 0.0}

        # B1 is the only terminal state in the course environment.
        terminal_states = {"B1"}
        iterations = 0
        delta = float("inf")

        for iteration in range(int(max_iterations)):
            new_values = {}
            for state in self.states:
                if state in terminal_states:
                    new_values[state] = 0.0
                    continue

                best_q = float("-inf")
                for action in self.actions:
                    transition = self.get_transition(state, action)
                    expected_reward = self.get_reward(state, action)
                    q_value = 0.0
                    for next_state, probability in transition.items():
                        q_value += probability * (
                            expected_reward + self.gamma * self.values[next_state]
                        )
                    best_q = max(best_q, q_value)
                new_values[state] = best_q

            delta = max(
                abs(new_values[state] - self.values[state])
                for state in self.states
            )
            self.values = new_values
            iterations = iteration + 1
            if delta < theta:
                break

        self._extract_policy()
        return {"iterations": iterations, "delta": delta}

    def _extract_policy(self):
        """Compute Q values from final V and choose the first maximizing action."""
        for state in self.states:
            if state == "B1":
                for action in self.actions:
                    self.q_values[state][action] = 0.0
                self.policy[state] = self.actions[0]
                continue

            for action in self.actions:
                transition = self.get_transition(state, action)
                expected_reward = self.get_reward(state, action)
                q_value = 0.0
                for next_state, probability in transition.items():
                    q_value += probability * (
                        expected_reward + self.gamma * self.values[next_state]
                    )
                self.q_values[state][action] = q_value

            best_action = self.actions[0]
            best_value = self.q_values[state][best_action]
            for action in self.actions[1:]:
                if self.q_values[state][action] > best_value:
                    best_action = action
                    best_value = self.q_values[state][action]
            self.policy[state] = best_action

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_policy(self, state):
        return self.policy[state]
