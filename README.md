# quickcluster

Benchmark scripts for the **QuickCluster** algorithm (Ailon & Liberty, Yale TR1412) and common baselines (k-means, spectral clustering) on synthetic text datasets.

## What's in this repo

- `opus4p5.py`, `gemini3_deepthink.py`, `chatgpt_2p2_pro.py`: independent implementation/benchmark variants.
- `clustering_benchmark_report.md`: example benchmark output.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python opus4p5.py
```

`chatgpt_2p2_pro.py` and `gemini3_deepthink.py` optionally use PyTorch for GPU acceleration; install `torch` separately if you want that.

## License

MIT — see `LICENSE`.

