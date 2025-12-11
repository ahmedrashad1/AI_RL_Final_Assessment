import os
import json
import csv
from pathlib import Path
from collections import deque

import yaml
import numpy as np
import matplotlib.pyplot as plt

from src.agent import Agent
from src.game import SnakeGameAI


# ---------- utils ----------

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_experiment_dir(config: dict) -> Path:
    """
    Creates experiments/<group>/<id>/ and saves a copy of the config there.
    """
    root_dir = Path(__file__).resolve().parents[1]   
    group = config["experiment"].get("group", "misc")
    exp_id = config["experiment"]["id"]

    exp_dir = root_dir / "experiments" / group / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    
    with open(exp_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f)

    
    notes_path = exp_dir / "notes.txt"
    if not notes_path.exists():
        with open(notes_path, "w") as f:
            f.write("Observations:\n")

    return exp_dir


def plot_and_save(scores, avg_last_100, title, out_path: Path):
    plt.figure()
    plt.plot(scores, label="Score")
    plt.plot(avg_last_100, label="Avg last 100")
    plt.xlabel("Episode")
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------- main training loop ----------

def run_experiment(config_path: str):
    # 1) load config
    config = load_config(config_path)

    # 2) make experiment folder
    exp_dir = create_experiment_dir(config)
    print(f"Saving logs to: {exp_dir}")

    
    seed = config["training"].get("seed", 0)
    np.random.seed(seed)
    

    # 4) create env + agent
    env_cfg = config.get("env", {})
    game = SnakeGameAI(
        w=env_cfg.get("width", 640),
        h=env_cfg.get("height", 480),
        has_wall=env_cfg.get("has_wall", False),
    )
    agent = Agent(config)

    num_episodes = config["training"]["num_episodes"]

    scores = []
    avg_last_100_list = []
    scores_window = deque(maxlen=100)

    metrics_rows = []

    best_score = 0

    for episode in range(1, num_episodes + 1):
        game.reset()
        done = False
        score = 0

        # one full game = one episode
        while not done:
            state_old = agent.get_state(game)
            action = agent.get_action(state_old)
            reward, done, score = game.play_step(action)
            state_new = agent.get_state(game)

            agent.train_short_memory(state_old, action, reward, state_new, done)
            agent.remember(state_old, action, reward, state_new, done)

        # end of episode
        agent.train_long_memory()
        agent.n_games += 1

        scores.append(score)
        scores_window.append(score)
        avg_last_100 = float(np.mean(scores_window))
        avg_last_100_list.append(avg_last_100)

        if score > best_score:
            best_score = score
            # optional: save best model
            # agent.model.save(file_name="best_model.pth")

        metrics_rows.append(
            [episode, score, avg_last_100, float(agent.epsilon)]
        )

        print(
            f"Episode {episode:3d} | "
            f"Score: {score:3d} | "
            f"Avg(100): {avg_last_100:6.2f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

    # ---------- save CSV ----------
    metrics_path = exp_dir / "metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "score", "avg_score_last_100", "epsilon"])
        writer.writerows(metrics_rows)

    # ---------- save final JSON ----------
    final_results = {
        "num_episodes": num_episodes,
        "best_score": int(best_score),
        "final_avg_last_100": float(avg_last_100_list[-1]),
        "all_scores": [int(s) for s in scores],
    }
    with open(exp_dir / "final_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    # ---------- save training curve ----------
    plot_path = exp_dir / "training_curve.png"
    plot_and_save(scores, avg_last_100_list,
                  title=config["experiment"]["id"],
                  out_path=plot_path)

    print("Training finished.")
    print(f"- metrics.csv saved to       {metrics_path}")
    print(f"- training_curve.png saved to {plot_path}")
    print(f"- final_results.json saved to {exp_dir / 'final_results.json'}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "configs" / "part_a_baseline.yaml"),
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    run_experiment(args.config)
