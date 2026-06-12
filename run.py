import argparse
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def configure_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(LOG_FORMAT)
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def load_config(config_path: str, logger: logging.Logger) -> dict:
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with config_file.open("r", encoding="utf-8") as handler:
            config = yaml.safe_load(handler)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in config file: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping with seed, window, and version fields")

    missing_fields = [field for field in ("seed", "window", "version") if field not in config]
    if missing_fields:
        raise ValueError(f"Config missing required fields: {', '.join(missing_fields)}")

    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    if not isinstance(seed, int):
        raise ValueError("Config field seed must be an integer")
    if not isinstance(window, int) or window <= 0:
        raise ValueError("Config field window must be a positive integer")
    if not isinstance(version, str) or not version:
        raise ValueError("Config field version must be a non-empty string")

    logger.info("Config loaded + validated: seed=%s window=%s version=%s", seed, window, version)
    return {"seed": seed, "window": window, "version": version}


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        raw_text = raw_text.replace("\r\n", "\n")
        if not raw_text.strip():
            raise pd.errors.EmptyDataError("Input file is empty")

        if raw_text.startswith('"') and raw_text.strip().endswith('"'):
            scaled_lines = [line.strip().strip('"') for line in raw_text.splitlines() if line.strip()]
            raw_text = "\n".join(scaled_lines)

        df = pd.read_csv(io.StringIO(raw_text))
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Input file is empty or contains no CSV data") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Invalid CSV format: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Unable to read input file: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV contains no rows")
    if "close" not in df.columns:
        raise ValueError("Missing required column: close")

    if df["close"].isnull().any():
        raise ValueError("Column close contains missing values")

    try:
        df["close"] = pd.to_numeric(df["close"], errors="raise")
    except Exception as exc:
        raise ValueError(f"Close column must contain only numeric values: {exc}") from exc

    logger.info("Loaded rows=%s from input file %s", len(df), input_path)
    return df


def compute_signals(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    logger.info("Computed rolling mean with window=%s", window)

    df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)
    df["signal"] = df["signal"].fillna(0).astype(int)
    logger.info("Generated binary signal for %s rows", len(df))
    return df


def build_success_metrics(version: str, seed: int, rows_processed: int, signal_rate: float, latency_ms: int) -> dict:
    return {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": latency_ms,
        "seed": seed,
        "status": "success",
    }


def build_error_metrics(version: str, error_message: str) -> dict:
    return {"version": version or "unknown", "status": "error", "error_message": error_message}


def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    path = Path(output_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handler:
        json.dump(payload, handler, indent=2)
    logger.info("Wrote metrics JSON to %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an MLOps-style batch signal job")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = configure_logger(args.log_file)
    logger.info("Job start")
    start_time = time.time()
    version = None
    metrics_payload = {}

    try:
        config = load_config(args.config, logger)
        version = config["version"]
        np.random.seed(config["seed"])
        logger.info("Seed set to %s", config["seed"])

        dataset = load_dataset(args.input, logger)
        processed = compute_signals(dataset, config["window"], logger)

        rows_processed = len(processed)
        signal_rate = float(processed["signal"].mean())
        latency_ms = int((time.time() - start_time) * 1000)

        metrics_payload = build_success_metrics(
            version=version,
            seed=config["seed"],
            rows_processed=rows_processed,
            signal_rate=signal_rate,
            latency_ms=latency_ms,
        )
        logger.info(
            "Metrics summary rows_processed=%s signal_rate=%.4f latency_ms=%s",
            rows_processed,
            signal_rate,
            latency_ms,
        )
        logger.info("Job finished status=success")
    except Exception as exc:
        error_text = str(exc)
        logger.exception("Job failed: %s", error_text)
        metrics_payload = build_error_metrics(version, error_text)
        logger.info("Job finished status=error")
    finally:
        try:
            write_metrics(args.output, metrics_payload, logger)
        except Exception as exc:
            logger.exception("Failed to write metrics file: %s", exc)
            print(json.dumps(build_error_metrics(version, f"Failed to write metrics file: {exc}"), indent=2))
            return 1

        print(json.dumps(metrics_payload, indent=2))

    return 0 if metrics_payload.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
