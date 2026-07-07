from pathlib import Path

import pandas as pd

from recipe_agent.data.preprocess import (
    _clean_ner_tags,
    deduplicate,
    drop_incomplete_rows,
    filter_gathered,
    load_raw,
    normalize_link,
    stratified_sample,
)

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_recipes.csv"


def test_load_raw_parses_stringified_lists():
    df = load_raw(SAMPLE_CSV)
    assert isinstance(df.loc[0, "ingredients"], list)
    assert isinstance(df.loc[0, "directions"], list)
    assert isinstance(df.loc[0, "NER"], list)
    assert len(df.loc[0, "ingredients"]) > 0


def test_drop_incomplete_rows_removes_missing_title_or_link_or_empty_fields():
    """Guards the bug found against the real RecipeNLG CSV: a NaN title crashed
    _title_key downstream, since the tiny hand-built fixture never had one."""
    df = pd.DataFrame(
        {
            "id": ["0", "1", "2", "3"],
            "title": [float("nan"), "Fine Recipe", "Blank Link", "Empty Ingredients"],
            "ingredients": [["a"], ["a"], ["a"], []],
            "directions": [["step"], ["step"], ["step"], ["step"]],
            "link": ["http://x", "http://x", "  ", "http://x"],
            "source": ["Gathered"] * 4,
            "NER": [[], [], [], []],
        }
    )
    cleaned = drop_incomplete_rows(df)
    assert list(cleaned["title"]) == ["Fine Recipe"]


def test_filter_gathered_drops_non_gathered_rows():
    df = load_raw(SAMPLE_CSV)
    filtered = filter_gathered(df)
    assert "Recipes1M" not in set(filtered["source"])
    assert len(filtered) < len(df)


def test_deduplicate_collapses_near_identical_chili_but_keeps_distinct_lasagnas():
    df = load_raw(SAMPLE_CSV)
    df = filter_gathered(df)
    deduped = deduplicate(df)

    chili_rows = deduped[deduped["title"].str.lower() == "classic beef chili"]
    assert len(chili_rows) == 1  # the two near-identical chili rows collapse to one

    lasagna_titles = set(deduped["title"])
    assert "Grandma's Lasagna" in lasagna_titles
    assert "Chicken Lasagna" in lasagna_titles  # different ingredients -> kept distinct


def test_deduplicate_keeps_same_title_rows_with_materially_different_ingredients():
    df = load_raw(SAMPLE_CSV)
    df = filter_gathered(df)
    deduped = deduplicate(df)
    casserole_rows = deduped[deduped["title"].str.lower() == "chicken and rice casserole"]
    assert len(casserole_rows) == 2  # creamy vs. cajun -- same title, genuinely different recipes


def test_deduplicate_keeps_more_complete_directions():
    df = load_raw(SAMPLE_CSV)
    df = filter_gathered(df)
    deduped = deduplicate(df)
    chili_row = deduped[deduped["title"].str.lower() == "classic beef chili"].iloc[0]
    # the v2 row has the longer/more complete directions in the fixture
    assert "season with salt" in " ".join(chili_row["directions"]).lower()


def test_normalize_link_adds_scheme_to_bare_domain():
    """Every link in the real RecipeNLG CSV looks like this -- www.cookbooks.com/...
    with no http(s):// -- which renders as a broken relative link in a citation."""
    assert normalize_link("www.cookbooks.com/Recipe-Details.aspx?id=987195") == (
        "https://www.cookbooks.com/Recipe-Details.aspx?id=987195"
    )
    assert normalize_link("food52.com/recipes/29377-raspberry-beer-cocktail") == (
        "https://food52.com/recipes/29377-raspberry-beer-cocktail"
    )


def test_normalize_link_leaves_schemed_urls_alone():
    assert normalize_link("https://example.com/x") == "https://example.com/x"
    assert normalize_link("http://example.com/x") == "http://example.com/x"


def test_normalize_link_handles_protocol_relative_urls():
    assert normalize_link("//example.com/x") == "https://example.com/x"


def test_normalize_link_handles_empty_string():
    assert normalize_link("") == ""


def test_clean_ner_tags_drops_metadata_noise_words():
    """Regression: real recipes in the dataset carry a literal 'Instructions' NER
    tag -- a NER-extraction error, not an ingredient -- which let an adversarial
    query containing the word "instructions" incorrectly clear the retrieval
    floor's lexical-match gate."""
    tags = ["chicken", "Instructions", "onion", "Ingredients", "garlic"]
    assert _clean_ner_tags(tags) == ["chicken", "onion", "garlic"]


def test_clean_ner_tags_keeps_real_ingredients_untouched():
    tags = ["chicken", "onion", "garlic"]
    assert _clean_ner_tags(tags) == tags


def test_stratified_sample_respects_requested_size():
    df = load_raw(SAMPLE_CSV)
    df = filter_gathered(df)
    df = deduplicate(df)
    sampled = stratified_sample(df, n=5, top_k_tags=50)
    assert len(sampled) == 5
