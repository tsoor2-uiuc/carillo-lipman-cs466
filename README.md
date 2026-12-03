# carillo-lipman-cs466
Carillo-Lipman Implementation

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Running the tests

```bash
python -m pytest
```

## Running the naive MSA

```python
from msa.fasta import read_fasta
from msa.naive_msa import naive_msa
from msa.scoring import make_scores, simple_matrix

seqs = [seq for _, seq in read_fasta("data/example.fasta")]  # or a list of strings
score_table = make_scores(simple_matrix("ACGT", match=1, mismatch=-1), gap=-2)

score, rows = naive_msa(seqs, score_table)
print(score)
print("\n".join(rows))
```

For proteins, use `load_matrix("path/to/BLOSUM62")` in place of `simple_matrix(...)`.
