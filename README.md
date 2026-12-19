# KnowMap AI

Turn a column of text into a searchable knowledge graph. KnowMap lets you explore how concepts connect across documents, inspect related nodes and export a smaller graph for further analysis.

**Streamlit · spaCy · Sentence Transformers · NetworkX · PyVis · SQLite**

## Try a small dataset

Save the following as `topics.csv`. After signing in, upload it in **Graph Builder & Processor** and select the `text` column.

```csv
text
Solar panels supply electricity to hospitals.
Hospitals use batteries for backup power.
Battery storage supports renewable energy.
```

Preprocess the text and build the graph. In the semantic search view, try **backup electricity**. Inspect the neighborhood around a result and export the subgraph as JSON. The exact matches depend on preprocessing and the embedding model.

## Run locally

Use a fresh Python environment. These dependencies are based on the application imports. The repository has no pinned environment.

```sh
python -m pip install streamlit pandas networkx pyvis neo4j torch sentence-transformers spacy PyJWT
python -m spacy download en_core_web_sm
python -c "from pathlib import Path; Path('uploads').mkdir(exist_ok=True)"
python -m streamlit run app.py
```

Open the local URL printed by Streamlit and create a test account. The first semantic search may download `all-MiniLM-L6-v2`. Allow network access for model downloads and local write access for SQLite and uploaded files.

## How it works

| Stage | Implementation |
| --- | --- |
| Sign-in and persistence | [Entry point](app.py) and [SQLite helpers](auth_db.py) manage accounts and application records. |
| Dataset selection | [Main workspace](pages/main_app.py) loads CSV files, previews columns and guides graph construction. |
| Graph exploration | [Graph utilities](kg_utils.py) handle language processing, similarity search, visualization and JSON export. |

Review [config.py](config.py) for the database location and Neo4j connection settings before using graph database features. Keep this version local with sample data and replace development secrets before shared use.
