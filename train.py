import numpy as np
import gymnasium as gym
import random
import json
import os

from config import (
    CUSTOM_MAP,
    IS_SLIPPERY,
    MAX_STEPS_PER_EPISODE,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    NUM_TRAINING_EPISODES,
    TRAINING_REWARDS_PATH,
)

# Create the FrozenLake environment
env = gym.make("FrozenLake-v1", desc=CUSTOM_MAP, is_slippery=IS_SLIPPERY)

print("Number of States:", env.observation_space.n)
print("Number of Actions:", env.action_space.n)
print("Map:")
for row in CUSTOM_MAP:
    print(row)
print("Slippery:", IS_SLIPPERY)

# Initialize Q-table
q_table = np.zeros((env.observation_space.n, env.action_space.n))

print("\nInitial Q-Table:\n")
print(q_table)

# ==========================
# Hyperparameters
# ==========================

num_episodes = NUM_TRAINING_EPISODES
max_steps_per_episode = MAX_STEPS_PER_EPISODE

learning_rate = 0.1
discount_rate = 0.99

exploration_rate = 1.0
max_exploration_rate = 1.0
min_exploration_rate = 0.01
exploration_decay_rate = 0.001

# List to store rewards
rewards_all_episodes = []

# ==========================
# Q-Learning Algorithm
# ==========================

for episode in range(num_episodes):

    # Reset environment
    state, info = env.reset()

    done = False
    rewards_current_episode = 0

    for step in range(max_steps_per_episode):

        # Exploration vs Exploitation
        exploration_rate_threshold = random.uniform(0, 1)

        if exploration_rate_threshold > exploration_rate:
            action = np.argmax(q_table[state, :])
        else:
            action = env.action_space.sample()

        # Take action
        new_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        # Update Q-table
        q_table[state, action] = q_table[state, action] * (1 - learning_rate) + \
            learning_rate * (
                reward +
                discount_rate * np.max(q_table[new_state, :])
            )

        state = new_state
        rewards_current_episode += reward

        if done:
            break

    # Exploration rate decay
    exploration_rate = min_exploration_rate + \
        (max_exploration_rate - min_exploration_rate) * \
        np.exp(-exploration_decay_rate * episode)

    rewards_all_episodes.append(rewards_current_episode)

# ==========================
# Training Complete
# ==========================

print("\n===================================")
print("Training Complete!")
print("===================================\n")
np.save(TRAINING_REWARDS_PATH, rewards_all_episodes)
print("Learned Q-Table:\n")
print(q_table)
np.save(MODEL_PATH, q_table)

with open(MODEL_CONFIG_PATH, "w") as f:
    json.dump(
        {
            "map": CUSTOM_MAP,
            "slippery": IS_SLIPPERY,
            "episodes": num_episodes,
            "max_steps_per_episode": max_steps_per_episode,
        },
        f,
        indent=4,
    )

file_directory = os.path.dirname(os.path.abspath(MODEL_PATH))
print("Q-table saved successfully at", file_directory)
print("Model config saved at", MODEL_CONFIG_PATH)
