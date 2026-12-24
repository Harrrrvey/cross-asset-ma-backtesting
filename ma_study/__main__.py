"""Run the study from a synthetic example, a local snapshot or Yahoo Finance."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from .analysis import study
from .data import demo, download, read_csv
from .plot import plot


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use synthetic prices")
    source.add_argument("--download", action="store_true", help="request Yahoo adjusted closes")
    source.add_argument("--csv", type=Path, help="load a local adjusted-close panel")
    parser.add_argument("--out", type=Path, help="output directory for this run")
    args = parser.parse_args(argv)
    mode = "demo" if args.demo else "yahoo" if args.download else "csv"
    label = {"demo": "Synthetic demo", "yahoo": "Yahoo Finance", "csv": "Local CSV"}[mode]
    out = args.out or Path("results") / mode
    try:
        if args.csv and args.csv.resolve() == (out / "prices.csv").resolve():
            raise ValueError("Choose a separate output folder to preserve your input CSV.")
        prices = demo() if args.demo else download() if args.download else read_csv(args.csv)
        tables = study(prices)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "prices.csv"
    prices.to_csv(snapshot)
    packages = ["numpy", "pandas", "scikit-learn", "matplotlib"]
    if args.download:
        packages.append("yfinance")
    metadata = {
        "source": label,
        "prices_sha256": sha256(snapshot.read_bytes()).hexdigest(),
        "packages": {pkg: version(pkg) for pkg in packages},
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv")
    plot(tables, out / "overview.png", label)
    print(f"{label} | Holdout Sharpe ratios")
    print(tables["holdout"].sharpe.unstack().round(3).to_string())
    print(f"Saved study to {out}")


if __name__ == "__main__":
    main()
