.PHONY: install install-locked lint format test corpus tasks run-langgraph run-deepagents report

install:
	pip install -e ".[dev,anthropic,plot]"

# Exact versions the published results were produced with (see requirements.lock).
install-locked:
	pip install -r requirements.lock
	pip install --no-deps -e .

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest

corpus:
	agentbench corpus

tasks:
	agentbench tasks

run-langgraph:
	agentbench run --agent langgraph --out results/langgraph.jsonl --resume

run-deepagents:
	agentbench run --agent deepagents --out results/deepagents.jsonl --resume

report:
	agentbench report --out results/RESULTS.md
