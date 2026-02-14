
# --- file: train.py ---
"""
Training script for the DQN agent.
Save this as: train.py
Run: python train.py
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from game_logic import TicTacToe, smart_logic

MODEL_PATH = 'dqn_model.pth'

class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 9)
        )

    def forward(self, x):
        return self.net(x)

class ReplayMemory:
    def __init__(self, capacity=50000):
        self.memory = deque(maxlen=capacity)

    def push(self, transition):
        self.memory.append(transition)

    def sample(self, n):
        return random.sample(self.memory, n)

    def __len__(self):
        return len(self.memory)

class DQNAgent:
    def __init__(self, lr=1e-3, gamma=0.99, eps=1.0, eps_min=0.1, eps_decay=0.9995, device='cpu'):
        self.device = device
        self.model = DQN().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.eps = eps
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.memory = ReplayMemory()

    def choose_action(self, state, env, player):
        # Rule-based smart move
        smart = smart_logic(env, player)
        if smart is not None:
            return smart

        # Epsilon-greedy
        if random.random() < self.eps:
            return random.choice(env.available_actions())

        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.model(s).cpu().numpy().flatten()
        masked = np.full(9, -np.inf)
        for a in env.available_actions():
            masked[a] = q[a]
        return int(np.argmax(masked))

    def push_memory(self, transition):
        self.memory.push(transition)

    def train_step(self, batch_size=64):
        if len(self.memory) < batch_size:
            return None
        batch = self.memory.sample(batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(np.stack(states), dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(np.stack(next_states), dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze()
        next_q = self.model(next_states).max(1)[0]
        targets = rewards + (1 - dones) * self.gamma * next_q

        loss = nn.MSELoss()(q_values, targets.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def save(self, path=MODEL_PATH):
        torch.save(self.model.state_dict(), path)

    def load(self, path=MODEL_PATH):
        self.model.load_state_dict(torch.load(path, map_location=self.device))


def train(episodes=20000, batch_size=64):
    env = TicTacToe()
    agent = DQNAgent()

    for ep in range(1, episodes+1):
        state = env.reset()
        done = False
        player = 1  # AI starts
        while not done:
            action = agent.choose_action(state, env, player)
            env.make_move(action, player)

            reward = 0.0
            if env.current_winner == player:
                reward = 1.0
                done = True
            elif env.is_draw():
                reward = 0.3
                done = True

            next_state = env.get_state()
            agent.push_memory((state, action, reward, next_state, done))

            # train
            agent.train_step(batch_size)

            state = next_state
            player *= -1

        # decay epsilon
        agent.eps = max(agent.eps_min, agent.eps * agent.eps_decay)

        if ep % 500 == 0:
            print(f"Episode {ep}\tMemory:{len(agent.memory)}\tEps:{agent.eps:.4f}")

    agent.save()
    print(f"Training finished. Model saved to {MODEL_PATH}")


if __name__ == '__main__':
    train()
