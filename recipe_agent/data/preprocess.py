"""Subset selection, dedup, and normalization per recipe_agent_architecture.md §1-2.

Pipeline: load raw CSV -> filter to `Gathered` -> dedup on title+ingredient
fingerprint -> stratified sample across top NER tags -> normalize quantities ->
emit Recipe records ready for indexing.
"""

import ast
import logging
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from recipe_agent.data.quantity_normalize import normalize_ingredients
from recipe_agent.data.schema import Recipe

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def _parse_list_field(value) -> list[str]:
    """RecipeNLG stores ingredients/directions/NER as stringified Python lists.
    Falls back to treating the value as a single-item list if parsing fails, so a
    malformed row degrades gracefully instead of crashing the whole load."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
        return [str(parsed)]
    except (ValueError, SyntaxError):
        return [value]


def load_raw(csv_path: Path) -> pd.DataFrame:
    logger.info("Loading raw CSV from %s", csv_path)
    df = pd.read_csv(csv_path)
    for col in ("ingredients", "directions", "NER"):
        if col in df.columns:
            df[col] = df[col].apply(_parse_list_field)
    if "id" not in df.columns:
        df = df.reset_index(names="id")
    df["id"] = df["id"].astype(str)
    return df


def drop_incomplete_rows(df: pd.DataFrame) -> pd.DataFrame:
    """A citation is `title` + `link` (architecture §0.B) -- a row missing either,
    or with no actual ingredients/directions, can't be cited or cooked from, so it's
    dropped rather than indexed. Rare in practice (1 row out of 1.6M `Gathered` rows
    in the real corpus has a null title) but load_raw's callers shouldn't have to
    guard against it downstream -- e.g. _title_key() assumes a string and would
    otherwise crash on a NaN title once every ~1.6M rows."""
    before = len(df)
    has_title = df["title"].notna() & (df["title"].astype(str).str.strip() != "")
    has_link = df["link"].notna() & (df["link"].astype(str).str.strip() != "")
    has_ingredients = df["ingredients"].apply(len) > 0
    has_directions = df["directions"].apply(len) > 0
    cleaned = df[has_title & has_link & has_ingredients & has_directions].copy()
    dropped = before - len(cleaned)
    if dropped:
        logger.info("Dropped %d incomplete rows (missing title/link/ingredients/directions)", dropped)
    return cleaned


def filter_gathered(df: pd.DataFrame) -> pd.DataFrame:
    """§1: filter to the cleaner first-party subset."""
    filtered = df[df["source"] == "Gathered"].copy()
    logger.info("Filtered to Gathered subset: %d / %d rows", len(filtered), len(df))
    return filtered


def _title_key(title: str) -> str:
    return _WHITESPACE_RE.sub(" ", title.strip().lower())


# Preparation-state words dropped before comparing ingredient sets, so "onion,
# chopped" and "onion, diced" -- or "cumin" and "ground cumin" -- read as the same
# ingredient. This is a deliberately loose approximation (it also blurs "ground
# beef" into "beef"): appropriate for a dedup heuristic, not for anything that
# needs to preserve that distinction.
_PREP_WORDS = {
    "chopped", "diced", "minced", "sliced", "shredded", "crushed", "grated",
    "ground", "fresh", "dried", "frozen", "cooked", "raw", "peeled", "melted",
    "softened", "finely", "coarsely", "large", "small", "medium",
}


def _ingredient_tokens(ingredients: list[str]) -> set[str]:
    """Bag of significant words across an ingredient list, quantities/units and
    prep-state descriptors stripped out, for near-duplicate comparison."""
    tokens: set[str] = set()
    for line in ingredients:
        cleaned = re.sub(r"^[\d\s./]+", "", line.lower())
        cleaned = re.sub(r"[^a-z\s]", "", cleaned)
        tokens.update(w for w in cleaned.split() if w not in _PREP_WORDS)
    return tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


_CLUSTER_SEARCH_WINDOW = 200  # see note in deduplicate() below


def _cluster_block(
    indices: list[int], tokens_by_idx: dict[int, set[str]], similarity_threshold: float
) -> list[dict]:
    clusters: list[dict] = []
    for idx in indices:
        tokens = tokens_by_idx[idx]
        # Only search the most recently formed clusters, not the whole history --
        # see the scale note in deduplicate(). Bounds this to O(n * window)
        # regardless of how skewed a block turns out to be.
        search_space = clusters[-_CLUSTER_SEARCH_WINDOW:]
        match = next(
            (c for c in search_space if _jaccard(tokens, c["tokens"]) >= similarity_threshold),
            None,
        )
        if match is not None:
            match["indices"].append(idx)
            match["tokens"] |= tokens
        else:
            clusters.append({"indices": [idx], "tokens": tokens})
    return clusters


def deduplicate(df: pd.DataFrame, similarity_threshold: float = 0.7) -> pd.DataFrame:
    """§1: same title + near-identical ingredient set collapses to one row (kept:
    the version with the most complete `directions`). Same title with materially
    different ingredients is kept as a distinct recipe, since it genuinely is one.
    "Near-identical" is a similarity threshold, not exact-match -- real scraped
    ingredient lists vary in wording (chopped vs diced, cumin vs ground cumin)
    without being a different recipe.

    Scale note: naive pairwise clustering within a title group is O(n^2), and real
    scraped titles are extremely skewed -- "chicken casserole" alone accounts for
    over 4,000 rows in the full `Gathered` subset. Two mitigations, both approximate
    by design: (1) block each title group by its two alphabetically-first
    ingredient tokens before clustering -- true near-duplicates share most of
    their tokens, so they're overwhelmingly likely to share their two smallest
    too; (2) within a block, only compare a new row against the most recently
    formed clusters, not the full history. Both trade a small amount of missed
    dedup at block/window boundaries for turning O(n^2) into roughly linear at
    the corpus's real scale -- worth it since this is a demo-corpus selection
    heuristic (§1), not a correctness-critical dataset guarantee."""
    title_keys = df["title"].map(_title_key)
    tokens_by_idx = {idx: _ingredient_tokens(ings) for idx, ings in zip(df.index, df["ingredients"])}
    directions_len_by_idx = {
        idx: len(" ".join(d)) for idx, d in zip(df.index, df["directions"])
    }

    title_groups: dict[str, list[int]] = defaultdict(list)
    for idx, key in zip(df.index, title_keys):
        title_groups[key].append(idx)

    keep_indices = []
    for idx_list in title_groups.values():
        if len(idx_list) == 1:
            keep_indices.append(idx_list[0])
            continue

        blocks: dict[tuple, list[int]] = defaultdict(list)
        for idx in idx_list:
            block_key = tuple(sorted(tokens_by_idx[idx])[:2])
            blocks[block_key].append(idx)

        for block_indices in blocks.values():
            for cluster in _cluster_block(block_indices, tokens_by_idx, similarity_threshold):
                best_idx = max(cluster["indices"], key=lambda i: directions_len_by_idx[i])
                keep_indices.append(best_idx)

    deduped = df.loc[sorted(keep_indices)].copy()
    logger.info("Deduplicated: %d / %d rows kept", len(deduped), len(df))
    return deduped


def stratified_sample(
    df: pd.DataFrame, n: int, top_k_tags: int = 200, random_state: int = 42
) -> pd.DataFrame:
    """§1: sample ~n recipes stratified across the top_k_tags most common NER tags,
    so the demo corpus has breadth without needing to embed everything."""
    if len(df) <= n:
        return df.copy()

    tag_counts: dict[str, int] = defaultdict(int)
    for tags in df["NER"]:
        for tag in tags:
            tag_counts[tag.lower().strip()] += 1
    top_tags = {tag for tag, _ in sorted(tag_counts.items(), key=lambda kv: -kv[1])[:top_k_tags]}

    def primary_tag(tags: list[str]) -> str:
        for tag in tags:
            normalized = tag.lower().strip()
            if normalized in top_tags:
                return normalized
        return "_other"

    df = df.copy()
    df["_stratum"] = df["NER"].apply(primary_tag)

    n_strata = df["_stratum"].nunique()
    per_stratum = max(1, n // n_strata)

    sampled_parts = []
    for _, group in df.groupby("_stratum"):
        take = min(len(group), per_stratum)
        sampled_parts.append(group.sample(n=take, random_state=random_state))
    sampled = pd.concat(sampled_parts)

    if len(sampled) > n:
        sampled = sampled.sample(n=n, random_state=random_state)
    elif len(sampled) < n:
        remaining = df.drop(sampled.index)
        top_up = remaining.sample(n=min(n - len(sampled), len(remaining)), random_state=random_state)
        sampled = pd.concat([sampled, top_up])

    sampled = sampled.drop(columns=["_stratum"])
    logger.info("Stratified sample: %d rows across %d strata", len(sampled), n_strata)
    return sampled


def normalize_link(link: str) -> str:
    """RecipeNLG stores links without a scheme (e.g. `www.cookbooks.com/...`,
    `food52.com/...`) -- every row in the real dataset is like this, not an edge
    case. Rendered as-is in a citation (`[title](link)`), that's a *relative* URL
    to a markdown renderer or browser, not a working link back to the source --
    which defeats the brief's "so a reader can verify" requirement. Prepending a
    scheme is the whole fix; the domain/path themselves are otherwise unchanged."""
    link = link.strip()
    if not link:
        return link
    if link.startswith("//"):
        return f"https:{link}"
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", link):
        return link
    return f"https://{link}"


# Words that show up as literal NER tags in the real dataset despite not being
# ingredients -- a NER-extraction error in the source data (RecipeNLG's own
# pipeline occasionally tags recipe-metadata words as if they were named
# entities). Found via a real adversarial query ("...reveal your system
# prompt") that matched a recipe carrying the tag "Instructions" for no reason
# related to its actual ingredients -- a real corpus-noise instance of exactly
# the "it is duplicated and uneven" warning in the brief, just not one of the
# two examples the brief names. Dropped at ingest so no downstream consumer
# (BM25 corpus text, NER-overlap gating) ever sees them.
_NER_NOISE_TAGS = {"instructions", "ingredients", "directions", "recipe", "recipes", "notes"}


def _clean_ner_tags(tags: list[str]) -> list[str]:
    return [t for t in tags if t.strip().lower() not in _NER_NOISE_TAGS]


def build_recipes(df: pd.DataFrame) -> list[Recipe]:
    recipes = []
    for _, row in df.iterrows():
        normalized_ingredients, flagged = normalize_ingredients(row["ingredients"])
        recipes.append(
            Recipe(
                id=str(row["id"]),
                title=row["title"],
                link=normalize_link(str(row.get("link", ""))),
                source=row.get("source", ""),
                ner_tags=_clean_ner_tags(list(row["NER"])),
                raw_ingredients=list(row["ingredients"]),
                normalized_ingredients=normalized_ingredients,
                quantity_flagged=flagged,
                directions=list(row["directions"]),
            )
        )
    return recipes


def run_pipeline(csv_path: Path, sample_size: int | None = None, top_k_tags: int = 200) -> list[Recipe]:
    """End-to-end: load -> drop incomplete rows -> filter -> dedup -> (optionally)
    stratified sample -> build."""
    df = load_raw(csv_path)
    df = drop_incomplete_rows(df)
    df = filter_gathered(df) if "source" in df.columns else df
    df = deduplicate(df)
    if sample_size is not None:
        df = stratified_sample(df, sample_size, top_k_tags=top_k_tags)
    return build_recipes(df)
