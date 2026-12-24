# Contributing

Bug reports and pull requests are welcome.

## Set up

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[api,test]"          # gateway, engines, load generator, cost model
pip install -e ".[train]"             # add PyTorch, Transformers and PEFT for the training tests
pytest -q
```

The tests need no network, no model download and no API key. Tests that need a package that is not
installed are skipped. The model server is replaced by a small stand-in (`tests/conftest.py`), and the
training tests build a tiny random model on the fly.

## Ground rules

- Numbers in the README and docs come from files in `results/`. If you change a benchmark, re-run it and
  commit the new result file together with the regenerated figures (`scripts/render_diagrams.sh`).
- Result files hold aggregates only. Datasets, model weights, training runs and per-document model outputs
  stay out of the repository (`data/`, `models/`, `runs/` are git-ignored).
- The core package has no third-party dependency. New dependencies go into an optional extra.
- Nothing in the serving path may send request content anywhere except the configured model server.
- Keep changes small and say in the pull request what you measured.

## Layout

See "Project layout" in the README.
