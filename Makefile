PYTHON ?= /opt/homebrew/opt/python@3.12/bin/python3.12
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
EQUIMIND := $(VENV)/bin/equimind

.PHONY: install dev-install lint typecheck test api web build docker-up docker-down clean

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e .

dev-install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	cd frontend && npm install

lint:
	$(VENV)/bin/ruff check src tests
	$(VENV)/bin/ruff format --check src tests

format:
	$(VENV)/bin/ruff check --fix src tests
	$(VENV)/bin/ruff format src tests

typecheck:
	$(VENV)/bin/mypy src

test:
	$(VENV)/bin/pytest

api:
	$(VENV)/bin/uvicorn equimind.api.app:create_app --factory --host 0.0.0.0 --port 8000 --reload

web:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache frontend/dist
