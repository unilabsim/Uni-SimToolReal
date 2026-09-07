.PHONY: test test-all check

test:
	uv run pytest

test-all: check test

check:
	uv run ruff check src tests
