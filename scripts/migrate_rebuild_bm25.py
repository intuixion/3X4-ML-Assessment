"""One-off migration: re-cleans NER tags (drops metadata-noise tags like the
literal "Instructions" tag some real recipes carry -- see preprocess.py's
_NER_NOISE_TAGS) and rebuilds just the BM25 portion of an already-built index
after the index_store.py tokenizer picked up stopword filtering. Neither change
touches embeddings, so this patches recipes.pkl and bm25.pkl in place without
re-running the ~20-minute dedup+embed pipeline.

Needed once for any index built before these two fixes existed -- otherwise a
query sharing only a connective word ("and"), a hyphen-split tag fragment
("all" from "all-purpose"), or a genuine match against noise-tag data
("instructions") can incorrectly clear the retrieval floor's lexical-match gate.

Usage: python scripts/migrate_rebuild_bm25.py
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recipe_agent.config import settings
from recipe_agent.data.preprocess import _clean_ner_tags
from recipe_agent.retrieval.index_store import IndexStore


def main() -> None:
    index_store = IndexStore(settings.index_dir_path, settings.embedding_model)
    index_store.load()

    tags_changed = 0
    for recipe in index_store.recipes.values():
        cleaned = _clean_ner_tags(recipe.ner_tags)
        if cleaned != recipe.ner_tags:
            recipe.ner_tags = cleaned
            tags_changed += 1

    with open(index_store.index_dir / "recipes.pkl", "wb") as f:
        pickle.dump(index_store.recipes, f)

    index_store.rebuild_bm25()
    print(
        f"Cleaned NER noise tags on {tags_changed}/{len(index_store.recipes)} recipes and "
        f"rebuilt BM25 at {settings.index_dir_path}"
    )


if __name__ == "__main__":
    main()
