import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from recipe_agent.api.routes_auth import router as auth_router
from recipe_agent.api.routes_chat import router as chat_router
from recipe_agent.api.routes_health import router as health_router
from recipe_agent.api.routes_recipes import router as recipes_router
from recipe_agent.api.routes_search import router as search_router
from recipe_agent.config import settings
from recipe_agent.data.preprocess import run_pipeline
from recipe_agent.generation.llm_client import get_llm_client
from recipe_agent.retrieval.index_store import IndexStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("recipe_agent")

MAX_REQUEST_BYTES = 100_000  # §5.3 request size limit


@asynccontextmanager
async def lifespan(app: FastAPI):
    index_store = IndexStore(settings.index_dir_path, settings.embedding_model)
    try:
        index_store.load()
        logger.info("Loaded existing index from %s (%d recipes)", settings.index_dir_path, len(index_store.recipes))
    except Exception:
        # Covers a missing bm25.pkl/recipes.pkl (FileNotFoundError) as well as
        # Chroma's own NotFoundError when the collection hasn't been created yet
        # -- both just mean "no index built here yet," not an error worth surfacing.
        logger.warning(
            "No index found at %s -- building from the sample dataset (%s) for local dev. "
            "Run scripts/build_index.py against the real RecipeNLG CSV for a real corpus.",
            settings.index_dir_path,
            settings.sample_csv_path,
        )
        recipes = run_pipeline(settings.sample_csv_path)
        index_store.build(recipes)

    app.state.index_store = index_store
    app.state.llm_client = get_llm_client()
    yield


app = FastAPI(title="RecipeNLG Chat Agent", lifespan=lifespan)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length is not None and int(content_length) > MAX_REQUEST_BYTES:
        return JSONResponse(status_code=413, content={"detail": "Request body too large"})
    return await call_next(request)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


app.include_router(health_router)
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(search_router)
app.include_router(recipes_router)
