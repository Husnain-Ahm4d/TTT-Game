# --- file: game_logic.py ---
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

    def reset(self):
        self.board = np.zeros((3,3), dtype=int)
        self.current_winner = None
        return self.get_state()

    def get_state(self):
        return self.board.flatten().astype(np.float32)

    def available_actions(self):
        return [i for i in range(9) if self.board.flatten()[i] == 0]

    def make_move(self, action, player):
        x, y = divmod(action, 3)
        if self.board[x][y] != 0:
            return False
        self.board[x][y] = player
        if self.check_winner(player):
            self.current_winner = player
        return True

    def check_winner(self, p):
        b = self.board
        for i in range(3):
            if all(b[i, :] == p) or all(b[:, i] == p):
                return True
        if b[0,0] == b[1,1] == b[2,2] == p: return True
        if b[0,2] == b[1,1] == b[2,0] == p: return True
        return False

    def is_draw(self):
        return np.all(self.board != 0) and self.current_winner is None


def check_win_flat(flat_board, p):
    b = np.array(flat_board).reshape(3,3)
    for i in range(3):
        if all(b[i,:] == p) or all(b[:,i] == p):
            return True
    if b[0,0]==b[1,1]==b[2,2]==p: return True
    if b[0,2]==b[1,1]==b[2,0]==p: return True
    return False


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

