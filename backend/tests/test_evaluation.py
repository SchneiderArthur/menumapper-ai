from app.evaluation.metrics import evaluate


FAKE_GROUPS = [
    {
        "canonical_name": "burger",
        "confidence": 0.95,
        "method": "fuzzy",
        "reason": None,
        "items": [
            {"normalized_name": "burger classic"},
            {"normalized_name": "classic burger"},
        ],
    },
    {
        "canonical_name": "salade",
        "confidence": 0.90,
        "method": "embedding",
        "reason": None,
        "items": [
            {"normalized_name": "salade cesar"},
            {"normalized_name": "caesar salad"},
        ],
    },
]


def test_precision_parfaite():
    pairs = [
        {"name_a": "burger classic", "name_b": "classic burger", "is_same": True},
        {"name_a": "salade cesar",   "name_b": "caesar salad",   "is_same": True},
    ]
    result = evaluate(pairs, FAKE_GROUPS)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


def test_faux_positif():
    pairs = [
        {"name_a": "burger classic", "name_b": "classic burger", "is_same": False},
    ]
    result = evaluate(pairs, FAKE_GROUPS)
    assert result["fp"] == 1
    assert result["precision"] == 0.0


def test_faux_negatif():
    pairs = [
        {"name_a": "burger classic", "name_b": "salade cesar", "is_same": True},
    ]
    result = evaluate(pairs, FAKE_GROUPS)
    assert result["fn"] == 1
    assert result["recall"] == 0.0


def test_paires_non_groupees():
    pairs = [
        {"name_a": "burger classic", "name_b": "salade cesar", "is_same": False},
    ]
    result = evaluate(pairs, FAKE_GROUPS)
    assert result["tn"] == 1
    assert result["tp"] == 0
