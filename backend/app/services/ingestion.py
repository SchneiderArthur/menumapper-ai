from pathlib import Path
from typing import Optional
import pandas as pd
import yaml

from app.models.items import NormalizedItem

MAPPINGS_PATH = Path(__file__).parent.parent / "config" / "source_mappings.yaml"


def load_mappings() -> dict:
    with open(MAPPINGS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ingest(csv_path: Path, source: str) -> list[NormalizedItem]:
    mappings = load_mappings()

    if source not in mappings:
        raise ValueError(f"Source inconnue : '{source}'. Sources disponibles : {list(mappings.keys())}")

    mapping = mappings[source]
    df = pd.read_csv(csv_path)

    column_rename = {
        v: k
        for k, v in mapping.items()
        if v is not None and v in df.columns
    }
    df = df.rename(columns=column_rename)

    items = []
    for _, row in df.iterrows():
        item = NormalizedItem(
            source=source,
            raw_name=str(row["item_name"]).strip(),
            normalized_name=str(row["item_name"]).strip().lower(),
            category=_get(row, "category"),
            price=_get_float(row, "price"),
            quantity=_get_int(row, "quantity"),
            date=_get(row, "date"),
        )
        items.append(item)

    return items


def _get(row: pd.Series, col: str) -> Optional[str]:
    if col in row and pd.notna(row[col]):
        return str(row[col]).strip()
    return None


def _get_float(row: pd.Series, col: str) -> Optional[float]:
    if col in row and pd.notna(row[col]):
        try:
            return float(row[col])
        except (ValueError, TypeError):
            return None
    return None


def _get_int(row: pd.Series, col: str) -> Optional[int]:
    if col in row and pd.notna(row[col]):
        try:
            return int(float(row[col]))
        except (ValueError, TypeError):
            return None
    return None
