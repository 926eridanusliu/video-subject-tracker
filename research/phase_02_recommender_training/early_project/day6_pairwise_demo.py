"""Learn one human preference from two frozen image vectors.

Run: .venv/bin/python day6_pairwise_demo.py
This is a gradient exercise on ONE training pair, not a validated recommender.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "work" / "day6_features" / "frozen_roi_features.pt"


def main():
    features = torch.load(DATA, map_location="cpu", weights_only=True)
    by_id = {tuple(row["identity"]): row for row in features["records"]}
    cup = by_id[("1", "2", "1")]["crop"]
    table = by_id[("1", "2", "2")]["crop"]
    assert cup.shape == table.shape == (1024,)
    assert not cup.requires_grad and not table.requires_grad

    torch.manual_seed(6)
    ranker = nn.Linear(1024, 1)
    optimizer = torch.optim.SGD(ranker.parameters(), lr=0.5)

    def report(phase):
        with torch.no_grad():
            cup_score = ranker(cup).item()
            table_score = ranker(table).item()
            loss = F.softplus(torch.tensor(table_score - cup_score)).item()
        print(f"{phase}: cup={cup_score:+.4f}, table={table_score:+.4f}, "
              f"cup-table={cup_score - table_score:+.4f}, pair_loss={loss:.4f}")

    report("before")
    for _ in range(25):
        optimizer.zero_grad()
        cup_score = ranker(cup)
        table_score = ranker(table)
        # Lower loss means the user's preferred cup scores above the table.
        loss = F.softplus(table_score - cup_score)
        loss.backward()
        optimizer.step()
    report("after ")
    print("The single training pair changed the ranker weights; it is not a test result.")


if __name__ == "__main__":
    main()
