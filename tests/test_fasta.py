import pytest

from msa.fasta import parse_fasta, read_fasta, write_fasta


def test_parse_multiline_blank_lines_and_case():
    text = ">seq1 some description\nacg\nTT\n\n>seq2\nGGA\n"
    assert parse_fasta(text) == [("seq1", "ACGTT"), ("seq2", "GGA")]


def test_parse_empty_sequence():
    assert parse_fasta(">a\n>b\nAC\n") == [("a", ""), ("b", "AC")]


def test_parse_rejects_data_before_header():
    with pytest.raises(ValueError, match="before first header"):
        parse_fasta("ACGT\n>a\nAC\n")


def test_parse_rejects_empty_header():
    with pytest.raises(ValueError, match="empty FASTA header"):
        parse_fasta(">\nAC\n")


def test_write_then_read_round_trip(tmp_path):
    records = [("a", "AC-GT" * 20), ("b", "")]
    path = tmp_path / "out.fasta"
    write_fasta(records, path, width=7)
    assert all(len(line) <= 7 for line in path.read_text().splitlines())
    assert read_fasta(path) == records
