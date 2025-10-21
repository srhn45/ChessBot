import chess
import numpy as np
import torch
import random
from torch.utils.data import Dataset

class GetInputTensor():
    def __init__(self, train=True):
        self.PIECE_MAP = {
            chess.PAWN: 0,
            chess.KNIGHT: 1,
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
            chess.KING: 5
        }
        self.train = train

    def board_array_per_piece(self, board: chess.Board):
        array = np.zeros((12, 8, 8), dtype=np.float32)
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                row = 7 - chess.square_rank(square)
                col = chess.square_file(square)
                base_index = self.PIECE_MAP[piece.piece_type]
                if piece.color == chess.BLACK:
                    base_index += 6  # offset for black pieces
                array[base_index][row][col] = 1
        return array

    def castling_rooks(self, board: chess.Board):
        array = [[0 for _ in range(8)] for _ in range(8)]
        if board.has_kingside_castling_rights(chess.WHITE):
            array[7][7] = 1  # h1
        if board.has_queenside_castling_rights(chess.WHITE):
            array[7][0] = 1  # a1
        if board.has_kingside_castling_rights(chess.BLACK):
            array[0][7] = 1  # h8
        if board.has_queenside_castling_rights(chess.BLACK):
            array[0][0] = 1  # a8
        return array

    def side_to_play(self, board: chess.Board):
        val = 1 if board.turn == chess.WHITE else -1
        return [[val for _ in range(8)] for _ in range(8)]

    def halfmove_clock_plane(self, board: chess.Board):
        val = min(board.halfmove_clock, 100) / 100.0  # normalize to [0, 1]
        return np.full((1, 8, 8), val, dtype=np.float32)

    def en_passant_plane(self, board: chess.Board):
        plane = np.zeros((1, 8, 8), dtype=np.float32)
        if board.ep_square is not None:
            row = 7 - chess.square_rank(board.ep_square)
            col = chess.square_file(board.ep_square)
            plane[0, row, col] = 1.0
        return plane


    def get_input_tensor(self, board: chess.Board):
        b = torch.tensor(self.board_array_per_piece(board), dtype=torch.float32)
        c = torch.tensor(self.castling_rooks(board), dtype=torch.float32).unsqueeze(0)
        s = torch.tensor(self.side_to_play(board), dtype=torch.float32).unsqueeze(0)
        h = torch.tensor(self.halfmove_clock_plane(board), dtype=torch.float32)
        e = torch.tensor(self.en_passant_plane(board), dtype=torch.float32)

        x = torch.cat([b, c, s, h, e], dim=0)

        if self.train and np.random.rand() < 0.5:
            x = torch.flip(x, [1])  # flip ranks

        return x


class FakeChessDataset(Dataset):
    def __init__(self, encoder, num_samples=100):
        self.samples = []
        for _ in range(num_samples):
            board = chess.Board()
            for _ in range(random.randint(5, 20)):
                if board.is_game_over():
                    break
                move = random.choice(list(board.legal_moves))
                board.push(move)

            x = encoder.get_input_tensor(board)
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                continue

            chosen_move = random.choice(legal_moves)
            move_index = chosen_move.from_square * 64 + chosen_move.to_square
            legal_indices = [m.from_square * 64 + m.to_square for m in legal_moves]

            self.samples.append((x, move_index, 1, legal_indices))



    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]