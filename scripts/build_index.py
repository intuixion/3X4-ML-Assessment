"""Builds the hybrid retrieval index from the RecipeNLG CSV, per
recipe_agent_architecture.md §1-3.

Usage:
    python scripts/build_index.py                       # uses raw CSV if present, else the sample set
    python scripts/build_index.py --sample-size 25000    # stratified sample size (§1: ~20-30k)
    python scripts/build_index.py --csv path/to/file.csv
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recipe_agent.config import settings
from recipe_agent.data.preprocess import run_pipeline
from recipe_agent.retrieval.index_store import IndexStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("build_index")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--top-k-tags", type=int, default=200)
    args = parser.parse_args()

    if args.csv is not None:
        csv_path = args.csv
    elif settings.raw_csv_path.exists():
        csv_path = settings.raw_csv_path
        if args.sample_size is None:
            args.sample_size = 25_000  # §1 default demo scale
    else:
        logger.warning("Raw CSV not found at %s -- falling back to the sample dataset", settings.raw_csv_path)
        csv_path = settings.sample_csv_path

    recipes = run_pipeline(csv_path, sample_size=args.sample_size, top_k_tags=args.top_k_tags)
    logger.info("Prepared %d recipes, building index...", len(recipes))

    index_store = IndexStore(settings.index_dir_path, settings.embedding_model)
    index_store.build(recipes)
    logger.info("Done. Index persisted at %s", settings.index_dir_path)


if __name__ == "__main__":
    main()
