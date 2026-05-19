from app.services.cleaning import clean_name


def test_lowercase():
    assert clean_name("Burger Classic") == "burger classic"


def test_accents():
    assert clean_name("Salade César") == "salade cesar"


def test_tiret():
    assert clean_name("Coca-Cola") == "coca cola"


def test_espaces_multiples():
    assert clean_name("burger   classic") == "burger classic"


def test_ponctuation():
    assert clean_name("Menu burger + frites") == "menu burger frites"


def test_chaine_vide():
    assert clean_name("") == ""


def test_combinaison():
    assert clean_name("  Éntrecôte Grillée!  ") == "entrecote grillee"
