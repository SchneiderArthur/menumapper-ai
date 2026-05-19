from pathlib import Path
from typing import Annotated
import tempfile

from fastapi import FastAPI, UploadFile, File, Form, HTTPException

from app.models.items import NormalizedItem, MatchGroup, MatchingState
from app.services.ingestion import ingest
from app.services.cleaning import clean_name
from app.pipelines.matching_graph import matching_pipeline

app = FastAPI(title="MenuMapper AI", version="0.1.0")

_state: dict = {
    "items": [],
    "final_groups": [],
    "sources_loaded": [],
}


@app.post("/normalize")
def normalize(
    file: Annotated[UploadFile, File()],
    source: Annotated[str, Form()],
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(file.file.read())
        tmp_path = Path(tmp.name)

    try:
        items = ingest(tmp_path, source)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)

    for item in items:
        item.normalized_name = clean_name(item.normalized_name)

    _state["items"] += [i.model_dump() for i in items]
    _state["sources_loaded"].append(source)

    all_items = [NormalizedItem(**i) for i in _state["items"]]

    result = matching_pipeline.invoke({
        "items": all_items,
        "embeddings": [],
        "candidate_pairs": [],
        "high_conf": [],
        "to_disambiguate": [],
        "final_groups": [],
    })

    _state["final_groups"] = result["final_groups"]

    return {
        "source": source,
        "items_ingested_this_call": len(items),
        "total_items": len(_state["items"]),
        "sources_loaded": _state["sources_loaded"],
        "groups_found": len(result["final_groups"]),
        "groups": result["final_groups"],
    }


@app.delete("/reset")
def reset():
    _state["items"] = []
    _state["final_groups"] = []
    _state["sources_loaded"] = []
    return {"message": "État réinitialisé."}


@app.get("/items", response_model=list[NormalizedItem])
def get_items():
    return _state["items"]


@app.get("/matches")
def get_matches():
    return _state["final_groups"]


@app.get("/quality-report")
def quality_report():
    groups = _state["final_groups"]
    items = _state["items"]

    if not items:
        return {"message": "Aucune donnée. Lance d'abord POST /normalize."}

    high = [g for g in groups if g["confidence"] >= 0.85]
    medium = [g for g in groups if 0.65 <= g["confidence"] < 0.85]
    low = [g for g in groups if g["confidence"] < 0.65]

    items_in_groups = sum(len(g["items"]) for g in groups)
    duplicate_count = sum(len(g["items"]) - 1 for g in groups)

    return {
        "items_ingested": len(items),
        "groups_detected": len(groups),
        "duplicates_detected": duplicate_count,
        "items_in_groups": items_in_groups,
        "confidence_breakdown": {
            "high_gte_085": len(high),
            "medium_065_085": len(medium),
            "low_lt_065": len(low),
        },
        "ambiguous_examples": [
            {
                "canonical": g["canonical_name"],
                "confidence": g["confidence"],
                "method": g["method"],
                "variants": [i["raw_name"] for i in g["items"]],
            }
            for g in low + medium
        ][:5],
    }
