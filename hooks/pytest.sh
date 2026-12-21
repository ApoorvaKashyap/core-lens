#!/usr/bin/env bash
# Same install flags as the CI tests job.
exec uv run --locked --all-extras --all-groups pytest -q
