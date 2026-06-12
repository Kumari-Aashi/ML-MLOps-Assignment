# ML-MLOps-Assignment

A deterministic MLOps batch pipeline built in Python for quantitative trading-signal extraction. Features complete reproducibility via config seeds, deep JSON/log observability, robust data validation, and a zero-configuration Docker runtime environment.

## Local run

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run locally:

```bash
python3 run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker

Build the image:

```bash
docker build -t mlops-task .
```

Run the container:

```bash
docker run --rm mlops-task
```

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 71,
  "seed": 42,
  "status": "success"
}
```

## Files included

- `run.py` — entrypoint for the batch pipeline
- `config.yaml` — deterministic config with seed/window/version
- `data.csv` — OHLCV dataset loaded by the job
- `requirements.txt` — Python dependencies
- `Dockerfile` — containerized runtime
- `metrics.json` — sample output from a successful run
- `run.log` — sample log from a successful run
