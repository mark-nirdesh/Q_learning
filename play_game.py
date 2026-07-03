import json
import os
import subprocess
import sys
import time

import gymnasium as gym
import numpy as np

from config import (
    CUSTOM_MAP,
    IS_SLIPPERY,
    MAX_STEPS_PER_EPISODE,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    REPORT_DIR,
)


NUM_EPISODES = 5
MAX_STEPS = MAX_STEPS_PER_EPISODE

ACTION_NAMES = {
    0: "LEFT",
    1: "DOWN",
    2: "RIGHT",
    3: "UP",
}


def load_q_table():
    if not MODEL_PATH.exists():
        print("Error: q_table.npy not found!")
        print("Please run train.py first.")
        sys.exit(1)

    q_table = np.load(MODEL_PATH)

    if MODEL_CONFIG_PATH.exists():
        with open(MODEL_CONFIG_PATH, "r") as f:
            model_config = json.load(f)

        config_matches = (
            model_config.get("map") == CUSTOM_MAP
            and model_config.get("slippery") == IS_SLIPPERY
        )

        if not config_matches:
            print("Error: this Q-table was trained for a different environment.")
            print("Trained map     :", model_config.get("map"))
            print("Current map     :", CUSTOM_MAP)
            print("Trained slippery:", model_config.get("slippery"))
            print("Current slippery:", IS_SLIPPERY)
            print("\nRun train.py again after changing CUSTOM_MAP or IS_SLIPPERY.")
            sys.exit(1)
    else:
        print("Error: q_table_config.json not found.")
        print("This looks like an old Q-table without environment metadata.")
        print("Run train.py once so the model is trained for the current config.")
        sys.exit(1)

    print("Trained Q-table loaded.\n")
    return q_table


def draw_board(board, state):
    os.system("cls" if os.name == "nt" else "clear")

    rows, cols = board.shape
    row = state // cols
    col = state % cols

    print("=" * (cols * 6))
    print("             FrozenLake")
    print("=" * (cols * 6))
    print()

    for r in range(rows):
        line = ""

        for c in range(cols):
            cell = board[r][c]

            if r == row and c == col:
                line += f"[{cell}] "
            else:
                line += f" {cell}  "

        print(line)

    print()


def save_report_data(q_table, rows, cols, successful_runs, failed_runs, episode_results, state_paths):
    REPORT_DIR.mkdir(exist_ok=True)

    np.save(REPORT_DIR / "q_table.npy", q_table)

    report_data = {
        "rows": rows,
        "cols": cols,
        "map": CUSTOM_MAP,
        "slippery": IS_SLIPPERY,
        "episodes": NUM_EPISODES,
        "successful_runs": successful_runs,
        "failed_runs": failed_runs,
        "success_rate": round((successful_runs / NUM_EPISODES) * 100, 2),
        "episode_results": episode_results,
        "paths": state_paths,
    }

    with open(REPORT_DIR / "results.json", "w") as f:
        json.dump(report_data, f, indent=4)

    np.savetxt(
        REPORT_DIR / "q_table.csv",
        q_table,
        delimiter=",",
        fmt="%.6f",
    )


def generate_pdf_report():
    print("\nGenerating PDF Report...\n")

    try:
        subprocess.run(
            [sys.executable, str(MODEL_PATH.parent / "FrozenLake_Qlearning" / "generate_report.py")],
            check=True,
            cwd=MODEL_PATH.parent,
        )
        print("FrozenLake_Report.pdf created successfully.")
    except FileNotFoundError:
        print("generate_report.py not found.")
        print("Skipping PDF generation.")
    except Exception as e:
        print("Report generation failed.")
        print(e)


def main():
    q_table = load_q_table()

    env = gym.make(
        "FrozenLake-v1",
        desc=CUSTOM_MAP,
        is_slippery=IS_SLIPPERY,
    )

    board = np.array([list(r) for r in CUSTOM_MAP])
    rows, cols = board.shape

    print(f"Map Size : {rows} x {cols}")
    print(f"Slippery : {IS_SLIPPERY}")

    successful_runs = 0
    failed_runs = 0
    episode_results = []
    state_paths = []

    for episode in range(NUM_EPISODES):
        state, info = env.reset()
        path = [int(state)]

        print(f"\nEpisode {episode + 1}")
        time.sleep(1)

        for step in range(MAX_STEPS):
            draw_board(board, state)

            action = int(np.argmax(q_table[state]))

            print("--------------------------------------")
            print(f"Episode : {episode + 1}")
            print(f"Step    : {step + 1}")
            print(f"State   : {state}")
            print(f"Action  : {ACTION_NAMES[action]}")
            print("--------------------------------------")
            print("\nQ-values")
            print(f"LEFT  : {q_table[state][0]:.3f}")
            print(f"DOWN  : {q_table[state][1]:.3f}")
            print(f"RIGHT : {q_table[state][2]:.3f}")
            print(f"UP    : {q_table[state][3]:.3f}")
            print()

            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            print(f"Reward : {reward}")

            state = new_state
            path.append(int(state))

            time.sleep(1)

            if done:
                draw_board(board, state)

                success = reward == 1

                if success:
                    successful_runs += 1
                    print("GOAL REACHED!")
                else:
                    failed_runs += 1
                    print("Fell into a Hole!")

                episode_results.append(
                    {
                        "episode": episode + 1,
                        "steps": step + 1,
                        "reward": int(reward),
                        "success": success,
                    }
                )

                state_paths.append(path)

                time.sleep(2)
                break

    env.close()

    save_report_data(
        q_table,
        rows,
        cols,
        successful_runs,
        failed_runs,
        episode_results,
        state_paths,
    )

    print("\n")
    print("=" * 60)
    print("                FINAL RESULTS")
    print("=" * 60)
    print(f"Map Size        : {rows} x {cols}")
    print(f"Slippery        : {IS_SLIPPERY}")
    print(f"Episodes Played : {NUM_EPISODES}")
    print(f"Successes       : {successful_runs}")
    print(f"Failures        : {failed_runs}")
    print(f"Success Rate    : {(successful_runs / NUM_EPISODES) * 100:.2f}%")
    print("\n")
    print("=" * 60)
    print("Final Q Table")
    print("=" * 60)
    print(q_table)
    print("=" * 60)

    generate_pdf_report()
    print("\nDemo Finished.")


if __name__ == "__main__":
    main()
