import torch
import random
import numpy as np
from collections import deque

from src.game import SnakeGameAI, Direction, Point
from src.model import Linear_QNet, QTrainer


class Agent:
    def __init__(self, config):
        self.n_games = 0

        # ----- RL hyperparams -----
        self.gamma = config["agent"]["gamma"]

        # ----- Epsilon schedule -----
        self.epsilon_start = config["epsilon"]["start"]
        self.epsilon_min = config["epsilon"]["min"]
        self.epsilon_decay_games = config["epsilon"]["decay_games"]
        self.epsilon = self.epsilon_start

        # ----- Replay memory -----
        self.memory = deque(maxlen=config["memory"]["size"])
        self.batch_size = config["memory"]["batch_size"]

        # ----- Neural network -----
        self.model = Linear_QNet(
            config["network"]["input_size"],
            config["network"]["hidden_layers"],   
            config["network"]["output_size"],
        )

        self.trainer = QTrainer(
            self.model,
            lr=config["network"]["learning_rate"],
            gamma=self.gamma,
        )

    # ---------------- STATE ----------------
    def get_state(self, game: SnakeGameAI):
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r))
            or (dir_l and game.is_collision(point_l))
            or (dir_u and game.is_collision(point_u))
            or (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r))
            or (dir_d and game.is_collision(point_l))
            or (dir_l and game.is_collision(point_u))
            or (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r))
            or (dir_u and game.is_collision(point_l))
            or (dir_r and game.is_collision(point_u))
            or (dir_l and game.is_collision(point_d)),

            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Food location
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y,  # food down
        ]

        return np.array(state, dtype=int)

    # --------------- MEMORY ----------------
    def remember(self, state, action, reward, next_state, done):
        """Store a transition in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        """Sample a batch from replay buffer and train."""
        if len(self.memory) > self.batch_size:
            mini_sample = random.sample(self.memory, self.batch_size)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    # --------------- ACTION ----------------
    def update_epsilon(self):
        # Linear decay with floor at epsilon_min
        decayed = self.epsilon_start - (self.n_games / self.epsilon_decay_games)
        self.epsilon = max(self.epsilon_min, decayed)

    def get_action(self, state):
        """ϵ-greedy action selection."""
        self.update_epsilon()

        final_move = [0, 0, 0]

        if random.random() < self.epsilon:
            # exploration
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            # exploitation
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move
