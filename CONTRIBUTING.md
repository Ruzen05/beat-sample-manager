# Contributing to Beat & Sample Manager

Thank you for your interest in contributing!

## Development Setup

1. Ensure Python `3.11+` and [`uv`](https://docs.astral.sh/uv/) are installed.
2. Install dependencies:
   ```bash
   uv sync --python 3.12
   ```
3. Verify code formatting, linting, and tests before submitting a pull request:
   ```bash
   uv run ruff format --check .
   uv run ruff check .
   uv run pytest -v
   ```

## Guidelines

- Keep DSP code dependency-light (NumPy + Python standard library only).
- Write clear, deterministic tests for any new analysis heuristic, database migration, CLI command, or API route.
- Follow PEP 8 / Ruff formatting (`line-length = 100`).
