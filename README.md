# The Specification Gap

Research code and data for **"The Specification Gap: Coordination Failure Under Partial Knowledge in Code Agents"**.

This repository contains the experimental framework, benchmark data, and analysis scripts used to study how specification detail affects multi-agent code generation coordination.

## What's included

- **`src/`** -- Core modules: LLM client wrapper and AST-based conflict detector
- **`scripts/`** -- Experiment runners (spec sensitivity, conflict resolution, divergence analysis)
- **`data/`** -- AmbigClass benchmark (101 tasks, 4 spec levels) and all experimental results
- **`paper/`** -- LaTeX source and compiled PDF
- **`tests/`** -- Unit tests

## Setup

Requires Python 3.11+.

```bash
pip install -e ".[dev]"
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY
```

## Running experiments

Each experiment script is self-contained:

```bash
# Spec sensitivity (main experiment)
python scripts/spec_sensitivity_experiment.py

# Conflict resolution (2x2 factorial)
python scripts/conflict_experiment.py

# Divergence analysis
python scripts/divergence_experiment.py

# Init visibility experiment
python scripts/init_visibility_experiment.py

# Build AmbigClass benchmark from ClassEval
python scripts/build_ambigclass.py
```

Results are saved as per-task JSON files in `data/`. Existing results are skipped (checkpointing), so delete a task's JSON to re-run it.

## Running tests

```bash
make test        # all tests
make test-unit   # unit tests only
```

## Data structure

```
data/
├── ambigclass/                    # Benchmark: 101 tasks x 4 spec levels (L0-L3)
├── classeval/                     # Source ClassEval tasks
├── conflict_results/              # Conflict resolution experiment
├── divergence_results/            # Divergence analysis
├── init_visibility_results_sonnet/
├── sensitivity_results_sonnet/    # Main spec sensitivity (Sonnet)
├── sensitivity_results_haiku/     # Haiku replication (run 1)
├── sensitivity_results_haiku_run2/
└── sensitivity_results_haiku_run3/
```

## License

MIT
