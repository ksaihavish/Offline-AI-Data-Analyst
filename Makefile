.PHONY: setup dev test check reset

SHELL := /bin/bash

setup:
	@python scripts/setup.py

dev:
	@echo "Starting backend (uvicorn :8000) + frontend (vite :5173)..."
	@cd frontend && npx -y concurrently \
		--names "API,WEB" \
		--prefix-colors "cyan,magenta" \
		--kill-others \
		"cd .. && python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload" \
		"npx vite --port 5173"

test:
	@python -m pytest

check:
	@echo "=== ruff ==="
	@python -m ruff check backend/ tests/
	@echo "=== mypy ==="
	@python -m mypy backend/interfaces/ backend/models/

reset:
	@echo "Resetting..."
	@rm -rf .cache .venv frontend/node_modules frontend/dist
	@rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "Done. Run 'make setup' to reinstall."
