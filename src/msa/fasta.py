"""Reading and writing FASTA files.

Records are plain ``(id, sequence)`` tuples.
"""

from pathlib import Path


def parse_fasta(text: str) -> list[tuple[str, str]]:
    """Parse FASTA text into ``(id, sequence)`` pairs.

    The id is the first word after ``>``. Sequences may span several lines,
    blank lines are ignored and letters are upper-cased.
    """
    records = []
    current_id = None
    chunks: list[str] = []

    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None:
                records.append((current_id, "".join(chunks)))
            header = line[1:].split()
            if not header:
                raise ValueError(f"line {line_number}: empty FASTA header")
            current_id, chunks = header[0], []
        else:
            if current_id is None:
                raise ValueError(f"line {line_number}: sequence data before first header")
            chunks.append(line.upper())

    if current_id is not None:
        records.append((current_id, "".join(chunks)))
    return records


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Read a FASTA file into ``(id, sequence)`` pairs."""
    return parse_fasta(Path(path).read_text())


def write_fasta(records: list[tuple[str, str]], path: str | Path, width: int = 60) -> None:
    """Write ``(id, sequence)`` pairs to a FASTA file, wrapping at ``width``."""
    lines = []
    for record_id, seq in records:
        lines.append(f">{record_id}")
        lines.extend(seq[i:i + width] for i in range(0, len(seq), width))
    Path(path).write_text("\n".join(lines) + "\n")
