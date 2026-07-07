"""One-off migration: patches an already-built data/index/recipes.pkl in place to
apply normalize_link() to every recipe's link, without re-running dedup/sampling/
embedding (link isn't part of the embedded or BM25-indexed text, so those are
unaffected). Needed once for indexes built before that normalization existed.

Usage: python scripts/migrate_normalize_links.py
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recipe_agent.config import settings
from recipe_agent.data.preprocess import normalize_link


def main() -> None:
    recipes_path = settings.index_dir_path / "recipes.pkl"
    with open(recipes_path, "rb") as f:
        recipes = pickle.load(f)

    changed = 0
    for recipe in recipes.values():
        normalized = normalize_link(recipe.link)
        if normalized != recipe.link:
            recipe.link = normalized
            changed += 1

    with open(recipes_path, "wb") as f:
        pickle.dump(recipes, f)

    print(f"Patched {changed}/{len(recipes)} recipe links at {recipes_path}")


if __name__ == "__main__":
    main()
