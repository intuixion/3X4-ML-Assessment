from pathlib import Path
from typing import ClassVar

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    recipe_raw_csv: str = "data/raw/RecipeNLG_dataset.csv"
    recipe_sample_csv: str = "data/sample/sample_recipes.csv"
    index_dir: str = "data/index"

    llm_provider: str = "mock"  # "mock" | "anthropic"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5"

    jwt_secret: str = "change-me-dev-secret"
    jwt_algorithm: str = "HS256"
    jwt_expiry_minutes: int = 30

    rate_limit_per_minute: int = 30

    # Retrieval tuning
    embedding_model: str = "all-MiniLM-L6-v2"
    fusion_candidate_pool: int = 30
    top_k_max: int = 8
    top_k_min: int = 3
    retrieval_score_floor: float = 0.4
    context_token_budget: int = 3000
    history_turns_kept: int = 2

    # Kaggle's own download unpacks to an "archive/" folder by default (that's
    # literally where it landed on the machine this was built on) rather than the
    # data/raw/ convention this project expects -- checked only as a fallback, in
    # that order, so a real dataset dropped in either place is found without
    # silently building from the tiny sample set instead.
    _RAW_CSV_FALLBACKS: ClassVar[tuple[str, ...]] = ("archive/RecipeNLG_dataset.csv",)

    @property
    def raw_csv_path(self) -> Path:
        configured = PROJECT_ROOT / self.recipe_raw_csv
        if configured.exists():
            return configured
        for fallback in self._RAW_CSV_FALLBACKS:
            candidate = PROJECT_ROOT / fallback
            if candidate.exists():
                return candidate
        return configured

    @property
    def sample_csv_path(self) -> Path:
        return PROJECT_ROOT / self.recipe_sample_csv

    @property
    def index_dir_path(self) -> Path:
        return PROJECT_ROOT / self.index_dir


settings = Settings()
