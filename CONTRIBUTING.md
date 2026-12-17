# Contributing

Issues and pull requests are welcome.

## Before you start

- For anything larger than a small fix, open an issue first so we can agree on the change.
- A new metric or system needs a test. Metrics are checked against NLTK in `tests/test_metrics.py`.

## Run the checks

```bash
uv sync --extra embed
uv run ruff check .
uv run ruff format --check .
uv run pytest -q     # no API key, no network
```

## Changing a result

The numbers in the README come from `results/test/`. If a change affects them, run `uv run storyfinder eval --save`, commit the new files, and update the README from them. Model replies are replayed from `results/cache`; a new prompt needs `--live` and a new cache, and the cost goes in the README.
