import numpy as np
from rapidfuzz import fuzz
from langgraph.graph import StateGraph, START, END

from app.models.items import MatchingState, NormalizedItem, MatchGroup, CandidatePair
from app.services.embeddings import compute_embeddings, cosine_similarity
from app.services.cleaning import clean_name

HIGH_CONF_THRESHOLD = 0.80
LOW_CONF_THRESHOLD = 0.50


def embed_items(state: MatchingState) -> dict:
    names = [clean_name(item.normalized_name) for item in state["items"]]
    vecs = compute_embeddings(names)
    return {"embeddings": vecs.tolist()}


def match_candidates(state: MatchingState) -> dict:
    items = state["items"]
    embeddings = np.array(state["embeddings"])
    pairs = []

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            emb_score = cosine_similarity(embeddings[i], embeddings[j])
            fuzzy_score = fuzz.token_sort_ratio(
                items[i].normalized_name,
                items[j].normalized_name,
            ) / 100.0
            score = max(emb_score, fuzzy_score)

            if score >= LOW_CONF_THRESHOLD:
                pair = CandidatePair(
                    item_a=items[i],
                    item_b=items[j],
                    score=round(score, 3),
                    method="embedding" if emb_score >= fuzzy_score else "fuzzy",
                )
                pairs.append(pair.model_dump())

    return {"candidate_pairs": pairs}


def classify_confidence(state: MatchingState) -> dict:
    high_conf = []
    to_disambiguate = []

    for pair in state["candidate_pairs"]:
        if pair["score"] >= HIGH_CONF_THRESHOLD:
            high_conf.append(pair)
        else:
            to_disambiguate.append(pair)

    return {"high_conf": high_conf, "to_disambiguate": to_disambiguate}


def _should_disambiguate(state: MatchingState) -> str:
    if state["to_disambiguate"]:
        return "llm_disambiguate"
    return "build_output"


def llm_disambiguate(state: MatchingState) -> dict:
    from app.services.llm import ask_llm
    import httpx

    confirmed = []
    for pair in state["to_disambiguate"]:
        name_a = pair["item_a"]["raw_name"]
        name_b = pair["item_b"]["raw_name"]
        try:
            result = ask_llm(name_a, name_b)
            if result.get("is_same_item"):
                pair["score"] = result.get("confidence", pair["score"])
                pair["method"] = "llm"
                pair["reason"] = result.get("reason")
                confirmed.append(pair)
        except (httpx.HTTPError, httpx.TimeoutException):
            # Ollama indisponible : on garde les paires avec score >= 0.65
            if pair["score"] >= 0.65:
                pair["method"] = "fallback"
                confirmed.append(pair)

    return {"high_conf": state["high_conf"] + confirmed}


def build_output(state: MatchingState) -> dict:
    groups: list[dict] = []

    for pair in state["high_conf"]:
        item_a = NormalizedItem(**pair["item_a"])
        item_b = NormalizedItem(**pair["item_b"])

        target = next(
            (g for g in groups if any(i.id in {item_a.id, item_b.id} for i in g["items"])),
            None,
        )
        if target is None:
            target = {"items": [], "score": pair["score"], "method": pair["method"]}
            groups.append(target)

        for item in (item_a, item_b):
            if item.id not in {i.id for i in target["items"]}:
                target["items"].append(item)
        target["score"] = max(target["score"], pair["score"])

    final_groups = []
    for g in groups:
        canonical = min(g["items"], key=lambda x: len(x.raw_name)).raw_name
        final_groups.append(
            MatchGroup(
                canonical_name=canonical,
                items=g["items"],
                confidence=round(g["score"], 3),
                method=g["method"],
                reason=None,
            ).model_dump()
        )

    return {"final_groups": final_groups}


def build_graph():
    graph = StateGraph(MatchingState)

    graph.add_node("embed_items", embed_items)
    graph.add_node("match_candidates", match_candidates)
    graph.add_node("classify_confidence", classify_confidence)
    graph.add_node("llm_disambiguate", llm_disambiguate)
    graph.add_node("build_output", build_output)

    graph.add_edge(START, "embed_items")
    graph.add_edge("embed_items", "match_candidates")
    graph.add_edge("match_candidates", "classify_confidence")
    graph.add_conditional_edges(
        "classify_confidence",
        _should_disambiguate,
        {"llm_disambiguate": "llm_disambiguate", "build_output": "build_output"},
    )
    graph.add_edge("llm_disambiguate", "build_output")
    graph.add_edge("build_output", END)

    return graph.compile()


matching_pipeline = build_graph()
