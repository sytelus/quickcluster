# Contributing

Thanks for helping improve **quickcluster**!

## Ways to contribute

- Report bugs and regressions (include a minimal reproduction where possible).
- Suggest improvements to the benchmark methodology or metrics.
- Add new similarity functions or clustering baselines.
- Improve docs and examples.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Before opening a PR

- Make sure the code runs locally for the relevant script(s).
- Run a quick syntax check:

```bash
python -m compileall .
```

## Pull requests

- Keep PRs focused and small when possible.
- Explain *why* the change is needed (not just what changed).
- If you change benchmark behavior, include the before/after impact in the PR description.

