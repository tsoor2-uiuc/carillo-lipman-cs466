from msa.dp_grid import backtrace, get_alignment_column, possible_moves


def test_possible_moves():
    assert possible_moves(1) == [(1,)]
    assert possible_moves(2) == [(0, 1), (1, 0), (1, 1)]
    moves = possible_moves(3)
    assert len(moves) == 7
    assert (0, 0, 0) not in moves


def test_get_alignment_column():
    seqs = ["ACG", "TT", "G"]
    # stepping into (2, 1, 1) with move (1, 0, 1) comes from (1, 1, 0)
    assert get_alignment_column(seqs, (2, 1, 1), (1, 0, 1)) == ("C", "-", "G")


def test_backtrace_with_dict_choices():
    seqs = ["AC", "A"]
    moves = possible_moves(2)  # [(0,1), (1,0), (1,1)]
    # path: (0,0) -(1,1)-> (1,1) -(1,0)-> (2,1)
    choices = {(1, 1): 2, (2, 1): 1}
    assert backtrace(seqs, moves, choices) == ["AC", "A-"]


def test_backtrace_empty_sequences():
    assert backtrace(["", ""], possible_moves(2), {}) == ["", ""]
