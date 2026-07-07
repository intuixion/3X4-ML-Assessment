FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY recipe_agent/ recipe_agent/
COPY scripts/ scripts/
COPY data/sample/ data/sample/

# data/raw (the real RecipeNLG CSV) and data/index (a pre-built index) are meant to
# be bind-mounted or baked in a derived image for a real deployment -- neither
# belongs in this base image. Without either mounted, the app falls back to
# building a small demo index from data/sample/ on first startup (see
# recipe_agent/api/main.py), so the container is runnable standalone out of the box.
RUN mkdir -p data/raw data/index

EXPOSE 8000

# Demo-scale only (recipe_agent_architecture.md §5.1): seeds the two fixed demo
# accounts on every start rather than requiring a separate provisioning step.
# A real deployment would provision data/users.json out-of-band and mount it in,
# not reseed on every container start.
CMD ["sh", "-c", "python scripts/seed_users.py && uvicorn recipe_agent.api.main:app --host 0.0.0.0 --port 8000"]
