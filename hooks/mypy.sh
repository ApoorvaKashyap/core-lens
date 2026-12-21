#!/usr/bin/env bash
# Same install flags and paths as the CI typecheck step; strict comes from pyproject.toml.
exec uv run --locked --all-extras --all-groups mypy tests/ src/ benchmarks/
