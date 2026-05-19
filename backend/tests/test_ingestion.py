from pathlib import Path
import pytest

from app.services.ingestion import ingest

SAMPLES = Path(__file__).parent.parent / "app" / "data" / "samples"


def test_ingest_lightspeed_retourne_bonne_quantite():
    items = ingest(SAMPLES / "lightspeed.csv", "lightspeed")
    assert len(items) == 12


def test_ingest_lightspeed_source_correcte():
    items = ingest(SAMPLES / "lightspeed.csv", "lightspeed")
    assert all(item.source == "lightspeed" for item in items)


def test_ingest_lightspeed_raw_name_preserve():
    items = ingest(SAMPLES / "lightspeed.csv", "lightspeed")
    noms = [item.raw_name for item in items]
    assert "Burger Classic" in noms


def test_ingest_normalized_name_est_lowercase():
    items = ingest(SAMPLES / "lightspeed.csv", "lightspeed")
    assert all(item.normalized_name == item.normalized_name.lower() for item in items)


def test_ingest_source_inconnue_leve_erreur():
    with pytest.raises(ValueError, match="Source inconnue"):
        ingest(SAMPLES / "lightspeed.csv", "clooma")


def test_ingest_square_a_une_quantite():
    items = ingest(SAMPLES / "square.csv", "square")
    burger = next(i for i in items if "burger" in i.raw_name.lower() and "menu" not in i.raw_name.lower())
    assert burger.quantity is not None


def test_ingest_tiller_colonnes_francaises():
    items = ingest(SAMPLES / "tiller.csv", "tiller")
    assert len(items) == 12
    assert items[0].raw_name == "Burger classique"
