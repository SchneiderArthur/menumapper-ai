import json
import httpx

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:1b"

PROMPT_TEMPLATE = """You are a restaurant menu expert. Two dish names come from different POS systems and may refer to the same dish.

Dish A: "{name_a}"
Dish B: "{name_b}"

Examples of same dish: "entrecote grillee" and "steak grille" = same. "burger classic" and "classic burger" = same.
Examples of different dishes: "burger classic" and "menu burger frites" = different (one is a combo meal).

Do they refer to the same dish? Reply ONLY with this JSON, no other text:
{{"is_same_item": true or false, "confidence": 0.0 to 1.0, "reason": "one short sentence"}}"""


def ask_llm(name_a: str, name_b: str) -> dict:
    prompt = PROMPT_TEMPLATE.format(name_a=name_a, name_b=name_b)

    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 80, "temperature": 0},
        },
        timeout=120.0,
    )
    response.raise_for_status()

    raw_text = response.json()["response"].strip()
    return _parse_json(raw_text, name_a, name_b)


def _parse_json(text: str, name_a: str, name_b: str) -> dict:
    try:
        start = text.find("{")
        if start == -1:
            raise ValueError("no JSON found")
        depth = 0
        end = start
        for i, c in enumerate(text[start:], start):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        return json.loads(text[start:end])
    except (json.JSONDecodeError, ValueError):
        return {
            "is_same_item": False,
            "confidence": 0.0,
            "reason": f"Réponse LLM non parsable : {text[:80]}",
        }
