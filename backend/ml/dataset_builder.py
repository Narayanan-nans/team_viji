"""Dataset loading utilities."""
from __future__ import annotations

import pandas as pd

from ..database import rows


def load_datasets(dataset_ids: list[str]) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in dataset_ids)
    found = rows(f"SELECT * FROM datasets WHERE id IN ({placeholders}) AND status='active'", tuple(dataset_ids))
    if len(found) != len(set(dataset_ids)):
        raise ValueError("One or more selected datasets are unavailable")
    return pd.concat([pd.read_csv(item["path"]) for item in found], ignore_index=True)

