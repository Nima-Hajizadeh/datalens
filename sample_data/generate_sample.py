"""Generate synthetic research dataset for DataLens verification and benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["Control", "Treatment_A", "Treatment_B", "Vehicle"]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "research_sample.tsv"


def generate_dataframe(rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic synthetic tabular research dataset."""
    if rows < 1:
        raise ValueError("--rows must be a positive integer.")

    rng = np.random.default_rng(seed)

    n_signal = int(round(rows * 0.10))
    n_bg = rows - n_signal
    n_pos = n_signal // 2
    n_neg = n_signal - n_pos

    # Background rows: 90%
    bg_lfc = rng.normal(0.0, 1.0, size=n_bg)
    bg_p = rng.uniform(1e-8, 1.0, size=n_bg)

    # Signal rows: 10% (log-uniform p-value in [1e-8, 0.01], split N(2.5, 0.5) / N(-2.5, 0.5))
    sig_p = np.power(10.0, rng.uniform(-8.0, -2.0, size=n_signal))
    sig_lfc_pos = rng.normal(2.5, 0.5, size=n_pos)
    sig_lfc_neg = rng.normal(-2.5, 0.5, size=n_neg)
    sig_lfc = np.concatenate([sig_lfc_pos, sig_lfc_neg])

    lfc = np.concatenate([bg_lfc, sig_lfc])
    p_val = np.concatenate([bg_p, sig_p])

    # Shuffle signal and background rows deterministically
    perm = rng.permutation(rows)
    lfc = lfc[perm]
    p_val = p_val[perm]

    # Identifiers, categories, score, and expression_level (~5% NA)
    ids = [f"S{i:06d}" for i in range(1, rows + 1)]
    categories = rng.choice(CATEGORIES, size=rows)
    scores = np.round(rng.normal(50.0, 15.0, size=rows), 4)

    expr = np.round(rng.lognormal(mean=2.0, sigma=1.0, size=rows), 4)
    na_mask = rng.random(rows) < 0.05
    expr_with_na = expr.astype(object)
    expr_with_na[na_mask] = np.nan

    return pd.DataFrame(
        {
            "id": ids,
            "category": categories,
            "score": scores,
            "log2_fold_change": np.round(lfc, 6),
            "p_value": p_val,
            "expression_level": expr_with_na,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic tabular research dataset (.tsv) for DataLens."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=2000,
        help="Number of rows to generate (default: 2000).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output TSV path (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args()

    df = generate_dataframe(rows=args.rows, seed=42)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, sep="\t", index=False, na_rep="NA")
    print(f"Generated {len(df):,} rows -> {args.output}")


if __name__ == "__main__":
    main()
