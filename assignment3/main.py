"""Reproduce the experiments and figures for BME1322 Assignment 3.

Run from the parent directory of ``assignment3``:

    python assignment3/main.py
"""

from collections import Counter
import random
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASSIGNMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ASSIGNMENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from glucose_env import (  # noqa: E402
    ACTION_NAMES,
    MAX_STEPS,
    STATE_NAMES,
    GlucoseEnv,
    collect_random_episodes,
)
from assignment3.model_based import ModelBasedAgent  # noqa: E402
from assignment3.q_learning import QLearningAgent  # noqa: E402


DATA_SEED = 2026
TRAIN_EPISODES = 2000
EVAL_EPISODES = 500
EVAL_SEED = 9026
FIGURE_DIR = ASSIGNMENT_DIR / "figures"
ACTION_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]


def evaluate_policy(policy, n_episodes=EVAL_EPISODES, seed_base=EVAL_SEED):
    """Evaluate a stationary policy with common environment seeds."""
    returns = []
    steps = []
    target_states = 0
    observed_states = 0
    hypoglycemia_terminations = 0

    for episode_index in range(n_episodes):
        env = GlucoseEnv(seed=seed_base + episode_index)
        state = env.reset()
        observed_states += 1
        target_states += int(state == "B3")
        total_return = 0.0
        done = False
        episode_steps = 0

        while not done:
            action = policy[state]
            state, reward, done, _info = env.step(action)
            total_return += reward
            episode_steps += 1
            observed_states += 1
            target_states += int(state == "B3")
            if done and state == "B1":
                hypoglycemia_terminations += 1

        returns.append(total_return)
        steps.append(episode_steps)

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "target_fraction": target_states / max(1, observed_states),
        "b1_rate": hypoglycemia_terminations / n_episodes,
        "mean_steps": float(np.mean(steps)),
    }


def greedy_action_with_random_ties(agent, state, rng):
    values = [agent.get_q_value(state, action) for action in ACTION_NAMES]
    best_value = max(values)
    best_actions = [
        action
        for action, value in zip(ACTION_NAMES, values)
        if value == best_value
    ]
    return rng.choice(best_actions)


def run_online_q_learning(mode, seed, n_episodes=500):
    """Collect online episodes while training one epsilon-greedy Q agent."""
    rng = random.Random(seed)
    agent = QLearningAgent(
        states=STATE_NAMES,
        actions=ACTION_NAMES,
        gamma=0.9,
        alpha=0.5,
        epsilon=0.3,
        epsilon_decay=0.995,
        epsilon_min=0.05,
        seed=seed,
    )
    episode_returns = []

    for episode_index in range(n_episodes):
        env = GlucoseEnv(seed=seed * 100_000 + episode_index)
        state = env.reset()
        total_return = 0.0
        done = False

        while not done:
            if rng.random() < agent.epsilon:
                action = rng.choice(ACTION_NAMES)
            else:
                action = greedy_action_with_random_ties(agent, state, rng)
            next_state, reward, done, _info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            total_return += reward
            state = next_state

        episode_returns.append(total_return)
        if mode == "decayed":
            agent.epsilon = max(
                agent.epsilon_min, agent.epsilon * agent.epsilon_decay
            )

    assert MAX_STEPS == 200
    return np.asarray(episode_returns, dtype=float)


def sliding_average(values, window=50):
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    running_sum = 0.0
    for index, value in enumerate(values):
        running_sum += value
        if index >= window:
            running_sum -= values[index - window]
        result[index] = running_sum / min(index + 1, window)
    return result


def plot_visit_histogram(full_data):
    action_counts = {
        state: Counter()
        for state in STATE_NAMES
    }
    for episode in full_data:
        for state, action, _reward, _next_state, _done in episode:
            action_counts[state][action] += 1

    labels = []
    values = []
    colors = []
    for state in STATE_NAMES:
        for action, color in zip(ACTION_NAMES, ACTION_COLORS):
            labels.append(f"{state}-{action}")
            values.append(action_counts[state][action])
            colors.append(color)

    fig, ax = plt.subplots(figsize=(16, 5.5))
    positions = np.arange(len(labels))
    ax.bar(positions, values, color=colors, width=0.82)
    ax.set_xticks(positions, labels, rotation=70, ha="right", fontsize=8)
    ax.set_ylabel("Visit count")
    ax.set_title("State-action visit counts in 2,000 random-policy episodes")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "visit_counts.png", dpi=180)
    plt.close(fig)
    return action_counts


def plot_model_values_and_policy(model_agent):
    states = STATE_NAMES[1:]
    values = [model_agent.get_value(state) for state in states]
    policies = [model_agent.get_policy(state) for state in states]
    colors = [ACTION_COLORS[ACTION_NAMES.index(action)] for action in policies]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(states, values, color=colors)
    for bar, action, value in zip(bars, policies, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.03 if value >= 0 else -0.09),
            f"{action}\n{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8,
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Estimated V(s)")
    ax.set_title("Model-based values and greedy actions (B2-B9)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color)
        for color in ACTION_COLORS
    ]
    ax.legend(handles, ACTION_NAMES, title="Action", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "model_value_policy.png", dpi=180)
    plt.close(fig)


def plot_q_table(q_agent):
    matrix = np.array(
        [
            [q_agent.get_q_value(state, action) for action in ACTION_NAMES]
            for state in STATE_NAMES
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(ACTION_NAMES)), ACTION_NAMES)
    ax.set_yticks(range(len(STATE_NAMES)), STATE_NAMES)
    ax.set_xlabel("Action")
    ax.set_ylabel("State")
    ax.set_title("Offline Q-Learning table")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )
    fig.colorbar(image, ax=ax, label="Q(s, a)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "q_table.png", dpi=180)
    plt.close(fig)


def plot_policy_comparison(model_agent, q_agent):
    states = STATE_NAMES[1:]
    model_policy = [model_agent.get_policy(state) for state in states]
    q_policy = [q_agent.get_policy(state) for state in states]
    rows = [model_policy, q_policy]

    fig, ax = plt.subplots(figsize=(9, 3.3))
    for row_index, (label, policies) in enumerate(
        zip(["Model-based", "Q-Learning"], rows)
    ):
        for column, (state, action) in enumerate(zip(states, policies)):
            color = ACTION_COLORS[ACTION_NAMES.index(action)]
            ax.add_patch(
                plt.Rectangle(
                    (column - 0.5, row_index - 0.45),
                    1,
                    0.9,
                    facecolor=color,
                    alpha=0.8,
                    edgecolor="white",
                )
            )
            ax.text(
                column,
                row_index,
                action,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
    ax.set_xlim(-0.5, len(states) - 0.5)
    ax.set_ylim(1.5, -0.5)
    ax.set_xticks(range(len(states)), states)
    ax.set_yticks([0, 1], ["Model-based", "Q-Learning"])
    ax.set_title("Greedy policy comparison on nonterminal states")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "policy_comparison.png", dpi=180)
    plt.close(fig)


def plot_ablation(ablation_rows):
    episode_counts = [row[0] for row in ablation_rows]
    metrics = [row[1] for row in ablation_rows]
    coverage = [row[2] for row in ablation_rows]
    metric_specs = [
        ("mean_return", "Mean undiscounted return"),
        ("target_fraction", "Fraction of time in B3"),
        ("b1_rate", "B1 termination rate"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.ravel()
    for axis, (metric_key, title) in zip(axes[:3], metric_specs):
        values = [result[metric_key] for result in metrics]
        axis.bar([str(count) for count in episode_counts], values, color="#4C78A8")
        axis.set_title(title)
        axis.set_xlabel("Training episodes")
        axis.grid(axis="y", alpha=0.25)
        for index, value in enumerate(values):
            axis.text(index, value, f"{value:.3f}", ha="center", va="bottom")

    minimum_visits = [item["min_pair_visits"] for item in coverage]
    bars = axes[3].bar(
        [str(count) for count in episode_counts],
        minimum_visits,
        color="#54A24B",
    )
    axes[3].set_yscale("log")
    axes[3].set_title("Least-visited state-action pair")
    axes[3].set_xlabel("Training episodes")
    axes[3].set_ylabel("Visit count (log scale)")
    axes[3].grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, minimum_visits):
        axes[3].text(
            bar.get_x() + bar.get_width() / 2,
            value,
            str(value),
            ha="center",
            va="bottom",
        )
    fig.suptitle("Model-Based Learning: Data-Volume Ablation")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ablation.png", dpi=180)
    plt.close(fig)


def plot_performance_comparison(model_metrics, q_metrics):
    metric_specs = [
        ("mean_return", "Mean undiscounted return"),
        ("target_fraction", "Fraction of time in B3"),
        ("b1_rate", "B1 termination rate"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for axis, (metric_key, title) in zip(axes, metric_specs):
        values = [model_metrics[metric_key], q_metrics[metric_key]]
        bars = axis.bar(["Model-based", "Q-Learning"], values, color=["#4C78A8", "#F58518"])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom",
            )
    fig.suptitle("Policy Evaluation on 500 Common Trajectories")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "performance_comparison.png", dpi=180)
    plt.close(fig)


def plot_online_curves(curves):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    colors = {"fixed": "#E45756", "decayed": "#54A24B"}
    labels = {"fixed": "Fixed epsilon = 0.3", "decayed": "Decayed epsilon"}
    for mode in ("fixed", "decayed"):
        matrix = np.vstack(curves[mode])
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        episodes = np.arange(1, mean.size + 1)
        ax.plot(episodes, mean, label=labels[mode], color=colors[mode])
        ax.fill_between(
            episodes,
            mean - std,
            mean + std,
            color=colors[mode],
            alpha=0.16,
        )
    ax.set_xlabel("Online training episode")
    ax.set_ylabel("Undiscounted return (50-episode moving average)")
    ax.set_title("Fixed vs decayed epsilon-greedy exploration (5 seeds)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "online_learning_curves.png", dpi=180)
    plt.close(fig)


def format_metrics(metrics):
    return (
        f"return={metrics['mean_return']:.4f} "
        f"(sd={metrics['std_return']:.4f}), "
        f"B3={metrics['target_fraction']:.4%}, "
        f"B1={metrics['b1_rate']:.4%}, "
        f"steps={metrics['mean_steps']:.2f}"
    )


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Collecting {TRAIN_EPISODES} random-policy episodes...")
    full_data = collect_random_episodes(n_episodes=TRAIN_EPISODES, seed=DATA_SEED)

    print("Training model-based agent...")
    model_agent = ModelBasedAgent(
        states=STATE_NAMES, actions=ACTION_NAMES, gamma=0.9, seed=0
    )
    model_agent.learn_model(full_data)
    vi_info = model_agent.run_value_iteration(theta=1e-4, max_iterations=1000)
    model_policy = {
        state: model_agent.get_policy(state) for state in STATE_NAMES
    }
    model_metrics = evaluate_policy(model_policy)

    print("Training offline Q-Learning agent...")
    q_agent = QLearningAgent(
        states=STATE_NAMES,
        actions=ACTION_NAMES,
        gamma=0.9,
        alpha=0.5,
        seed=0,
    )
    q_agent.learn(full_data, mode="fixed")
    q_policy = {state: q_agent.get_policy(state) for state in STATE_NAMES}
    q_metrics = evaluate_policy(q_policy)

    print("Running data-volume ablation...")
    ablation_rows = []
    for episode_count in (500, 1000, 2000):
        subset = full_data[:episode_count]
        agent = ModelBasedAgent(STATE_NAMES, ACTION_NAMES, gamma=0.9, seed=0)
        agent.learn_model(subset)
        agent.run_value_iteration(theta=1e-4, max_iterations=1000)
        policy = {state: agent.get_policy(state) for state in STATE_NAMES}
        metrics = evaluate_policy(policy)
        pair_visits = Counter(
            (state, action)
            for episode in subset
            for state, action, _reward, _next_state, _done in episode
        )
        coverage = {
            "transitions": sum(pair_visits.values()),
            "min_pair_visits": min(pair_visits.values()),
            "visited_pairs": len(pair_visits),
        }
        ablation_rows.append((episode_count, metrics, coverage))

    print("Running online exploration experiment (5 seeds)...")
    online_curves = {"fixed": [], "decayed": []}
    for seed in (1, 2, 3, 4, 5):
        for mode in ("fixed", "decayed"):
            returns = run_online_q_learning(mode=mode, seed=seed, n_episodes=500)
            online_curves[mode].append(sliding_average(returns, window=50))

    print("Creating figures...")
    action_counts = plot_visit_histogram(full_data)
    plot_model_values_and_policy(model_agent)
    plot_q_table(q_agent)
    plot_policy_comparison(model_agent, q_agent)
    plot_ablation(ablation_rows)
    plot_performance_comparison(model_metrics, q_metrics)
    plot_online_curves(online_curves)

    nonterminal_states = STATE_NAMES[1:]
    matching = sum(
        model_agent.get_policy(state) == q_agent.get_policy(state)
        for state in nonterminal_states
    )

    print("\n=== MODEL-BASED: VALUES / POLICY ===")
    for state in STATE_NAMES:
        print(
            f"{state}: V={model_agent.get_value(state): .6f}, "
            f"policy={model_agent.get_policy(state)}"
        )
    print(f"VI iterations={vi_info['iterations']}, delta={vi_info['delta']:.8f}")

    print("\n=== VISITS (state totals and sparse state-actions) ===")
    state_totals = {
        state: sum(action_counts[state].values()) for state in STATE_NAMES
    }
    print(", ".join(f"{state}={count}" for state, count in state_totals.items()))
    pairs = [
        (state, action, action_counts[state][action])
        for state in STATE_NAMES
        for action in ACTION_NAMES
    ]
    print(
        "Action pair count range:",
        f"min={min(count for _, _, count in pairs)}, "
        f"max={max(count for _, _, count in pairs)}",
    )
    print("Ten least-visited pairs:")
    for state, action, count in sorted(pairs, key=lambda item: item[2])[:10]:
        print(f"  {state}-{action}: {count}")

    print("\n=== OFFLINE EVALUATION ===")
    print("Model-based:", format_metrics(model_metrics))
    print("Q-Learning: ", format_metrics(q_metrics))
    print(
        f"Policy agreement on B2-B9: {matching}/{len(nonterminal_states)} "
        f"({matching / len(nonterminal_states):.2%})"
    )

    print("\n=== ABLATION ===")
    for episode_count, metrics, coverage in ablation_rows:
        print(
            f"{episode_count}: {format_metrics(metrics)}, "
            f"transitions={coverage['transitions']}, "
            f"visited_pairs={coverage['visited_pairs']}, "
            f"min_pair_visits={coverage['min_pair_visits']}"
        )

    print("\n=== POLICY DIAGNOSTIC ON DATA SUBSETS ===")
    for episode_count in (500, 1000, 1500, 2000):
        diagnostic_model = ModelBasedAgent(
            STATE_NAMES, ACTION_NAMES, gamma=0.9, seed=0
        )
        diagnostic_model.learn_model(full_data[:episode_count])
        diagnostic_model.run_value_iteration(theta=1e-4, max_iterations=1000)
        diagnostic_q = QLearningAgent(
            STATE_NAMES,
            ACTION_NAMES,
            gamma=0.9,
            alpha=0.5,
            seed=0,
        )
        diagnostic_q.learn(full_data[:episode_count], mode="fixed")
        differences = [
            (
                state,
                diagnostic_model.get_policy(state),
                diagnostic_q.get_policy(state),
            )
            for state in STATE_NAMES[1:]
            if diagnostic_model.get_policy(state) != diagnostic_q.get_policy(state)
        ]
        if differences:
            detail = ", ".join(
                f"{state}:model={model_action}/q={q_action}"
                for state, model_action, q_action in differences
            )
        else:
            detail = "none"
        print(f"{episode_count} episodes: {detail}")

    print("\n=== Q TABLE ===")
    print("state  " + "  ".join(f"{action:>10s}" for action in ACTION_NAMES))
    for state in STATE_NAMES:
        values = [q_agent.get_q_value(state, action) for action in ACTION_NAMES]
        print(f"{state:<6s} " + "  ".join(f"{value:10.5f}" for value in values))

    print("\n=== ONLINE FINAL 50-EPISODE AVERAGES ===")
    for mode in ("fixed", "decayed"):
        finals = [curve[-50:].mean() for curve in online_curves[mode]]
        print(
            f"{mode}: mean={np.mean(finals):.4f}, sd={np.std(finals):.4f}, "
            f"seeds={', '.join(f'{value:.4f}' for value in finals)}"
        )

    print(f"\nFigures written to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
