import recipe_agent.config as config_module
from recipe_agent.config import Settings


def test_raw_csv_path_uses_configured_path_when_it_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    configured = raw_dir / "RecipeNLG_dataset.csv"
    configured.write_text("data")

    settings = Settings(recipe_raw_csv="data/raw/RecipeNLG_dataset.csv")
    assert settings.raw_csv_path == configured


def test_raw_csv_path_falls_back_to_kaggles_default_archive_folder(tmp_path, monkeypatch):
    """Kaggle's own download unpacks to archive/, not this project's data/raw/
    convention -- the fallback exists so a real dataset just extracted from the
    Kaggle zip is found without the user having to move it first."""
    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    fallback = archive_dir / "RecipeNLG_dataset.csv"
    fallback.write_text("data")

    settings = Settings(recipe_raw_csv="data/raw/RecipeNLG_dataset.csv")
    assert settings.raw_csv_path == fallback


def test_raw_csv_path_prefers_configured_path_over_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    configured = raw_dir / "RecipeNLG_dataset.csv"
    configured.write_text("configured")
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    (archive_dir / "RecipeNLG_dataset.csv").write_text("fallback")

    settings = Settings(recipe_raw_csv="data/raw/RecipeNLG_dataset.csv")
    assert settings.raw_csv_path == configured


def test_raw_csv_path_returns_configured_path_when_nothing_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    settings = Settings(recipe_raw_csv="data/raw/RecipeNLG_dataset.csv")
    assert settings.raw_csv_path == tmp_path / "data" / "raw" / "RecipeNLG_dataset.csv"
