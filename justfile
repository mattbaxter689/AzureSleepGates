set dotenv-load := true

# Submit the DSL pipeline to Azure ML
run:
    uv run orchestrator.py --allow-dirty

# Create you Azure ML environment
environment:
    uv run infra/environment/create_environment.py

# Sync and install dependencies
sync:
    uv sync --frozen

# Run the test suite
test:
    uv run pytest --disable-warnings

# Promot the shadow challenger to champion. Requires `az login`
promot:
    uv run python -m gates.promote_challenger_gate
