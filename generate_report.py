import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import REPORT_DIR


RESULT_FILE = os.path.join(REPORT_DIR, "results.json")
QTABLE_FILE = os.path.join(REPORT_DIR, "q_table.npy")

PDF_FILE = os.path.join(REPORT_DIR, "FrozenLake_Report.pdf")
POLICY_IMG = os.path.join(REPORT_DIR, "policy_map.png")
CURVE_IMG = os.path.join(REPORT_DIR, "learning_curve.png")

ACTION_SYMBOLS = {
    0: "<",
    1: "v",
    2: ">",
    3: "^",
}


def load_data():
    with open(RESULT_FILE, "r") as f:
        data = json.load(f)

    q_table = np.load(QTABLE_FILE)
    return data, q_table


def create_policy_map(data, q_table):
    rows = data["rows"]
    cols = data["cols"]
    board = data["map"]

    policy = []

    for r in range(rows):
        row = []

        for c in range(cols):
            cell = board[r][c]
            state = r * cols + c

            if cell in ("H", "G", "S"):
                row.append(cell)
            else:
                action = int(np.argmax(q_table[state]))
                row.append(ACTION_SYMBOLS[action])

        policy.append(row)

    return policy


def save_policy_image(data, policy):
    rows = data["rows"]
    cols = data["cols"]

    fig, ax = plt.subplots(figsize=(cols * 1.2, rows * 1.2))

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_xticks(np.arange(cols + 1))
    ax.set_yticks(np.arange(rows + 1))
    ax.grid(True)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    for r in range(rows):
        for c in range(cols):
            ax.text(
                c + 0.5,
                rows - r - 0.5,
                policy[r][c],
                fontsize=22,
                ha="center",
                va="center",
            )

    plt.title("Optimal Policy")
    plt.savefig(POLICY_IMG, dpi=300, bbox_inches="tight")
    plt.close()


def save_learning_curve(data):
    episode_results = data["episode_results"]
    reward_history = [x["reward"] for x in episode_results]

    plt.figure(figsize=(8, 4))
    plt.plot(
        range(1, len(reward_history) + 1),
        np.cumsum(reward_history),
        linewidth=2,
    )
    plt.xlabel("Episode")
    plt.ylabel("Cumulative Reward")
    plt.title("Performance During Demonstration")
    plt.grid(True)
    plt.savefig(CURVE_IMG, dpi=300, bbox_inches="tight")
    plt.close()


def save_q_table_csv(q_table):
    df = pd.DataFrame(q_table, columns=["LEFT", "DOWN", "RIGHT", "UP"])
    df.index.name = "State"
    df.to_csv(os.path.join(REPORT_DIR, "q_table.csv"))


def build_pdf(data, q_table):
    rows = data["rows"]
    cols = data["cols"]
    episodes = data["episodes"]
    success = data["successful_runs"]
    failure = data["failed_runs"]
    success_rate = data["success_rate"]
    slippery = data["slippery"]

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(PDF_FILE)
    elements = []

    elements.append(
        Paragraph("<b><font size=20>Q-Learning on FrozenLake</font></b>", styles["Title"])
    )
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Environment Details</b>", styles["Heading2"]))

    env_table = [
        ["Map Size", f"{rows} x {cols}"],
        ["Episodes Played", str(episodes)],
        ["Slippery", str(slippery)],
        ["Successful Episodes", str(success)],
        ["Failed Episodes", str(failure)],
        ["Success Rate", f"{success_rate:.2f}%"],
    ]

    table = Table(env_table, colWidths=[2.5 * inch, 3 * inch])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )

    elements.append(table)
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Final Q Table</b>", styles["Heading2"]))

    table_data = [["State", "LEFT", "DOWN", "RIGHT", "UP"]]

    for i in range(len(q_table)):
        table_data.append(
            [
                str(i),
                f"{q_table[i][0]:.3f}",
                f"{q_table[i][1]:.3f}",
                f"{q_table[i][2]:.3f}",
                f"{q_table[i][3]:.3f}",
            ]
        )

    qt = Table(table_data)
    qt.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )

    elements.append(qt)
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Optimal Policy</b>", styles["Heading2"]))
    elements.append(Image(POLICY_IMG, width=4.5 * inch, height=4.5 * inch))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("<b>Performance Graph</b>", styles["Heading2"]))
    elements.append(Image(CURVE_IMG, width=6 * inch, height=3 * inch))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Summary</b>", styles["Heading2"]))

    summary = f"""
    The trained Q-learning agent completed {episodes} evaluation episodes.<br/><br/>
    Successful Episodes : {success}<br/>
    Failed Episodes : {failure}<br/>
    Success Rate : {success_rate:.2f}%<br/><br/>
    The policy map illustrates the best action selected from each traversable state
    according to the learned Q-table.
    """

    elements.append(Paragraph(summary, styles["BodyText"]))
    doc.build(elements)


def main():
    data, q_table = load_data()
    policy = create_policy_map(data, q_table)
    save_policy_image(data, policy)
    save_learning_curve(data)
    save_q_table_csv(q_table)
    build_pdf(data, q_table)

    print("=========================================")
    print("FrozenLake_Report.pdf created successfully.")
    print("=========================================")


if __name__ == "__main__":
    main()
