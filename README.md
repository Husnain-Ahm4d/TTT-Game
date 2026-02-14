# Tic-Tac-Toe with Deep Q-Network (DQN) AI

## Introduction

This project implements a Tic-Tac-Toe game where an AI agent learns to play optimally using Deep Q-Network (DQN), a reinforcement learning algorithm. The AI is trained through self-play, improving its strategy over time. Users can then play against the trained AI via a command-line interface.

The project consists of several Python scripts that handle game logic, training, and gameplay. It uses PyTorch for the neural network implementation and NumPy for numerical operations.

## Technologies and Concepts

### Programming Language
- **Python**: The entire project is written in Python, a high-level, interpreted programming language known for its simplicity and extensive libraries for scientific computing and machine learning.

### Libraries
- **NumPy**: A fundamental package for scientific computing in Python. It provides support for large, multi-dimensional arrays and matrices, along with a collection of mathematical functions to operate on these arrays.
  - **Why used**: NumPy is used for representing the Tic-Tac-Toe board as a 3x3 array and performing efficient numerical operations on it.
  - **How it works**: The board is initialized as `np.zeros((3,3), dtype=int)`, where 0 represents empty cells, 1 represents AI (X), and -1 represents human (O).

- **PyTorch**: An open-source machine learning library based on the Torch library. It provides tensor computation with strong GPU acceleration and deep neural networks built on a tape-based autograd system.
  - **Why used**: PyTorch is used to implement the DQN neural network, handle tensor operations, and manage the model's training and inference.
  - **How it works**: PyTorch's `nn.Module` is subclassed to create the DQN network, which consists of fully connected layers. The library handles automatic differentiation for backpropagation during training.

### Key Concepts

#### Reinforcement Learning (RL)
Reinforcement Learning is a type of machine learning where an agent learns to make decisions by interacting with an environment. The agent receives rewards or penalties for its actions and aims to maximize cumulative rewards over time.

- **Why used**: RL is ideal for game-playing AI because it allows the agent to learn optimal strategies through trial and error, without explicit programming of game rules.
- **How it works in this project**: The AI agent plays Tic-Tac-Toe games against itself. It receives rewards for winning (+1), draws (+0.3), and losses (0). Over many episodes, it learns to choose actions that maximize future rewards.

#### Deep Q-Network (DQN)
DQN is a deep learning variant of Q-learning, a model-free RL algorithm. It uses a neural network to approximate the Q-function, which estimates the expected future rewards for each action in a given state.

- **Why used**: DQN can handle complex state spaces that traditional Q-learning cannot. Tic-Tac-Toe's state space (3^9 = 19683 possible states) is manageable but benefits from the generalization capabilities of neural networks.
- **How it works**: The DQN takes the current board state as input (flattened 9-element array) and outputs Q-values for each of the 9 possible actions. The agent selects actions using an epsilon-greedy policy during training.

#### Experience Replay
A technique where the agent stores past experiences (state, action, reward, next state) in a buffer and samples random batches for training. This breaks correlations between consecutive experiences and improves learning stability.

- **Why used**: Experience replay helps stabilize training by reducing variance and allowing the agent to learn from diverse experiences multiple times.
- **How it works**: Experiences are stored in a deque (double-ended queue) with a maximum capacity. During training, random batches are sampled to update the network.

#### Epsilon-Greedy Policy
A policy that selects the best action with probability (1 - ε) and a random action with probability ε. The ε value decays over time to shift from exploration to exploitation.

- **Why used**: This balances exploration (trying new actions) and exploitation (using known good actions) during training.
- **How it works**: Initially, ε = 1.0 (mostly random actions). It decays to ε_min = 0.1 over episodes, allowing the agent to explore early and exploit learned knowledge later.

#### Tic-Tac-Toe Game Logic
The rules and mechanics of the Tic-Tac-Toe game, including board representation, move validation, win checking, and draw detection.

- **Why used**: Provides the environment for the RL agent to interact with.
- **How it works**: The board is a 3x3 grid. Players alternate placing X's and O's. A player wins by getting three in a row (horizontally, vertically, or diagonally). If the board fills without a winner, it's a draw.

## Workflow

### Installation
1. Ensure Python 3.7+ is installed.
2. Install dependencies: `pip install -r requirements.txt`

### Training the AI
1. Run `python train.py`
2. The script will train the DQN agent for 20,000 episodes.
3. Progress is printed every 500 episodes.
4. The trained model is saved as `dqn_model.pth`.

### Playing Against the AI
1. Run `python play.py`
2. Choose who starts (you or AI).
3. Enter moves as numbers 1-9 corresponding to board positions.
4. The AI will respond with its moves.
5. The game continues until someone wins or it's a draw.

## Code Explanation

### requirements.txt
```
numpy
torch
```
This file lists the project dependencies. NumPy for array operations and PyTorch for neural networks and tensor computations.

### game_logic.py

```python
"""
Game logic for Tic-Tac-Toe.
Save this as: game_logic.py
"""
import numpy as np

class TicTacToe:
    def __init__(self):
        # 0 = empty, 1 = AI (X), -1 = Human (O)
        self.board = np.zeros((3,3), dtype=int)
        self.current_winner = None
```
- The `TicTacToe` class encapsulates the game state.
- `__init__`: Initializes the board as a 3x3 NumPy array of zeros and sets `current_winner` to None.

```python
    def reset(self):
        self.board = np.zeros((3,3), dtype=int)
        self.current_winner = None
        return self.get_state()
```
- `reset`: Resets the board and winner, returns the flattened state for RL.

```python
    def get_state(self):
        return self.board.flatten().astype(np.float32)
```
- `get_state`: Flattens the 3x3 board into a 1D array of 9 floats, suitable for neural network input.

```python
    def available_actions(self):
        return [i for i in range(9) if self.board.flatten()[i] == 0]
```
- `available_actions`: Returns a list of indices (0-8) where the board is empty.

```python
    def make_move(self, action, player):
        x, y = divmod(action, 3)
        if self.board[x][y] != 0:
            return False
        self.board[x][y] = player
        if self.check_winner(player):
            self.current_winner = player
        return True
```
- `make_move`: Converts action (0-8) to board coordinates, places the player's mark if valid, checks for win.

```python
    def check_winner(self, p):
        b = self.board
        for i in range(3):
            if all(b[i, :] == p) or all(b[:, i] == p):
                return True
        if b[0,0] == b[1,1] == b[2,2] == p: return True
        if b[0,2] == b[1,1] == b[2,0] == p: return True
        return False
```
- `check_winner`: Checks rows, columns, and diagonals for three in a row of player `p`.

```python
    def is_draw(self):
        return np.all(self.board != 0) and self.current_winner is None
```
- `is_draw`: Returns True if board is full and no winner.

```python
def check_win_flat(flat_board, p):
    b = np.array(flat_board).reshape(3,3)
    for i in range(3):
        if all(b[i,:] == p) or all(b[:,i] == p):
            return True
    if b[0,0]==b[1,1]==b[2,2]==p: return True
    if b[0,2]==b[1,1]==b[2,0]==p: return True
    return False
```
- `check_win_flat`: Similar to `check_winner` but works on flattened board arrays.

```python
def smart_logic(env, player):
    """Return a smart move (win or block) or None"""
    board = env.board.flatten()

    # Try to win
    for action in env.available_actions():
        temp = board.copy()
        temp[action] = player
        if check_win_flat(temp, player):
            return action

    # Try to block opponent
    opp = -player
    for action in env.available_actions():
        temp = board.copy()
        temp[action] = opp
        if check_win_flat(temp, opp):
            return action

    return None
```
- `smart_logic`: Implements basic AI logic - first try to win, then try to block opponent. Returns the action or None.

```python
def render_board(env):
    b = env.board.flatten()
    symbols = []
    for i, v in enumerate(b):
        if v == 1:
            symbols.append('X')
        elif v == -1:
            symbols.append('O')
        else:
            symbols.append(str(i+1))  
    rows = [" | ".join(symbols[i*3:(i+1)*3]) for i in range(3)]
    sep = "\n---------\n"
    return sep.join(rows)
```
- `render_board`: Converts the board to a string representation with X, O, or position numbers.

### play.py

```python
"""
Play script. Loads saved model and plays against human in CLI.
Save as: play.py
Run: python play.py
"""

import torch
from game_logic import TicTacToe, render_board, smart_logic
from train import DQNAgent

MODEL_PATH = 'dqn_model.pth'
```
- Imports necessary modules and sets the model path.

```python
def human_move(env):
    avail = env.available_actions()
    while True:
        try:
            user = input('Your move (1-9): ').strip()
            if user.lower() in ('q','quit','exit'):
                print('Exiting.')
                return None
            pos = int(user)
            if pos < 1 or pos > 9:
                print('Enter number 1-9.')
                continue
            action = pos - 1
            if action not in avail:
                print('Position taken or invalid. Choose another.')
                continue
            return action
        except ValueError:
            print('Enter a valid integer 1-9.')
```
- `human_move`: Handles user input for moves, validates input and availability.

```python
def play():
    device = 'cpu'
    env = TicTacToe()
    agent = DQNAgent(device=device)
    try:
        agent.load(MODEL_PATH)
        print(f'Loaded model from {MODEL_PATH}')
    except Exception as e:
        print('Could not load model, playing with untrained network (behaviour may be poor).')
```
- `play`: Initializes environment and agent, attempts to load saved model.

```python
    # Let human choose who starts
    while True:
        first = input('Who starts? (1 = You, 2 = AI) [default 1]: ').strip()
        if first == '' or first == '1':
            player = -1  # human is -1, will move first
            break
        if first == '2':
            player = 1
            break
        print('Choose 1 or 2')
```
- Prompts user to choose who starts the game.

```python
    state = env.reset()

    while True:
        print('\n' + render_board(env) + '\n')

        if player == -1:
            action = human_move(env)
            if action is None:
                return
        else:
            # use agent: set eps=0 to be greedy
            agent.eps = 0.0
            action = agent.choose_action(state, env, player)
            print(f'AI chooses: {action+1}')

        env.make_move(action, player)

        if env.current_winner:
            print('\n' + render_board(env) + '\n')
            winner = 'AI' if env.current_winner == 1 else 'You'
            print(f'Winner: {winner}')
            break

        if env.is_draw():
            print('\n' + render_board(env) + '\n')
            print('Draw!')
            break

        state = env.get_state()
        player *= -1

    print('Game over.')
```
- Main game loop: displays board, gets moves, checks for end conditions, switches players.

```python
if __name__ == '__main__':
    play()
```
- Entry point to run the play function.

### train.py

```python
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
```
- Imports and constants.

```python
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
```
- `DQN`: Neural network with 3 fully connected layers. Input: 9 (board state), hidden: 64, output: 9 (Q-values).

```python
class ReplayMemory:
    def __init__(self, capacity=50000):
        self.memory = deque(maxlen=capacity)

    def push(self, transition):
        self.memory.append(transition)

    def sample(self, n):
        return random.sample(self.memory, n)

    def __len__(self):
        return len(self.memory)
```
- `ReplayMemory`: Stores experiences in a deque, samples random batches.

```python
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
```
- `DQNAgent`: Initializes the DQN model, optimizer, and hyperparameters.

```python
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
```
- `choose_action`: First tries smart logic, then epsilon-greedy with DQN.

```python
    def push_memory(self, transition):
        self.memory.push(transition)
```
- `push_memory`: Adds experience to replay buffer.

```python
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
```
- `train_step`: Samples batch, computes Q-learning targets, updates network.

```python
    def save(self, path=MODEL_PATH):
        torch.save(self.model.state_dict(), path)

    def load(self, path=MODEL_PATH):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
```
- `save` and `load`: Save/load model weights.

```python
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
```
- `train`: Main training loop, plays games, collects experiences, trains agent.

```python
if __name__ == '__main__':
    train()
```
- Entry point.

## Definitions and Explanations with Examples

### State
In RL, a state represents the current situation of the environment. In this project, the state is the flattened 9-element array representing the Tic-Tac-Toe board.

**Example**: An empty board is `[0, 0, 0, 0, 0, 0, 0, 0, 0]`. After X plays in the center: `[0, 0, 0, 0, 1, 0, 0, 0, 0]`.

### Action
An action is a move the agent can take. In Tic-Tac-Toe, actions are the 9 possible board positions (0-8).

**Example**: Action 4 places a mark in the center of the board.

### Reward
A scalar value given to the agent after taking an action. It indicates how good the action was.

**Example**: +1 for winning, +0.3 for draw, 0 for loss or non-terminal moves.

### Episode
A complete sequence of states, actions, and rewards from start to end of a game.

**Example**: One full Tic-Tac-Toe game from empty board to win/draw.

### Q-Value
The expected future reward for taking a specific action in a specific state.

**Example**: Q(state, action=4) = 0.8 means taking action 4 in that state leads to expected reward of 0.8.

### Neural Network Forward Pass
The process of feeding input through the network to get output.

**Example**: Input `[0,0,0,0,1,0,0,0,0]` → Network → Output `[0.1, 0.2, 0.3, 0.4, 0.8, 0.6, 0.7, 0.9, 0.5]` (Q-values for each action).

### Backpropagation
The algorithm for computing gradients and updating network weights.

**Example**: After computing loss, gradients flow backward through the network, adjusting weights to reduce future losses.

### Loss Function
A measure of how well the network's predictions match the targets.

**Example**: MSE Loss = mean((predicted_Q - target_Q)^2) across the batch.

This README provides a comprehensive overview of the Tic-Tac-Toe DQN project, covering all aspects of the code, concepts, and workflow in detail.