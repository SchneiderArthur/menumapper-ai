# MenuMapper AI

Pipeline de normalisation et matching de données menu restaurant.

Ingère des exports CSV hétérogènes (Lightspeed, Square, Tiller), normalise les données dans un schéma commun, et détecte les quasi-doublons entre sources en combinant fuzzy matching, embeddings sémantiques et un LLM local.

## Stack

Python 3.11 · FastAPI · LangGraph · sentence-transformers · rapidfuzz · Ollama (llama3.2:1b) · pytest

## Installation

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Ollama doit tourner en local avec le modèle llama3.2:1b :

```bash
ollama pull llama3.2:1b
```

## Lancement

```bash
cd backend
$env:PYTHONPATH = "."       # PowerShell
uvicorn app.main:app --reload --port 8000
```

API disponible sur `http://localhost:8000/docs`

## Utilisation

```bash
# 1. Reset
DELETE /reset

# 2. Uploader les sources une par une
POST /normalize   file=lightspeed.csv   source=lightspeed
POST /normalize   file=square.csv       source=square
POST /normalize   file=tiller.csv       source=tiller

# 3. Consulter les résultats
GET /matches
GET /quality-report
```

## Tests

```bash
cd backend
$env:PYTHONPATH = "."
python -m pytest tests/ -v
```

18 tests · cleaning · ingestion · évaluation

## Limites connues

- Données fictives simulées à partir des formats publics Lightspeed/Square/Tiller
- Problème de transitivité dans le groupement (piste : Union-Find)
- llama3.2:1b peu fiable sur les cas nuancés — contraint par la RAM disponible
- État en mémoire : les données sont perdues au redémarrage du serveur

## Structure

```
backend/
  app/
    services/     ingestion · cleaning · embeddings · llm
    pipelines/    matching_graph.py (LangGraph)
    evaluation/   metrics.py
    models/       items.py (Pydantic)
    config/       source_mappings.yaml
    data/         samples/ · annotated/
  tests/
docs/
  compte-rendu.html
  entretien.html
```
