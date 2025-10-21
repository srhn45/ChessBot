import chess

def move_to_index(move: chess.Move) -> int:
    return move.from_square * 64 + move.to_square # a1 = 0, h8 = 63

def index_to_move(board: chess.Board, index: int) -> chess.Move:
    from_sq = index // 64
    to_sq = index % 64

    if chess.square_rank(to_sq) in [0, 7] and abs(from_sq - to_sq) in [7, 8, 9] and board.piece_type_at(from_sq) == chess.PAWN:
        return chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
    return chess.Move(from_sq, to_sq)
