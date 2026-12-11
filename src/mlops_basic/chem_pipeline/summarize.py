import argparse
import json
from pathlib import Path
from statistics import fmean

from mlops_basic.chem_pipeline.csv_io import read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Сводная статистика растворов")
    parser.add_argument("--decimal-places", type=int, required=True)
    args = parser.parse_args()
    if args.decimal_places < 0:
        parser.error("--decimal-places должен быть неотрицательным")
    _, rows = read_rows(Path("data/processed/calculated.csv"))
    metrics = {
        "row_count": len(rows),
        "mean_amount_mol": (
            round(fmean(float(row["amount_mol"]) for row in rows), args.decimal_places)
            if rows
            else None
        ),
        "mean_concentration_mol_per_l": (
            round(
                fmean(float(row["concentration_mol_per_l"]) for row in rows),
                args.decimal_places,
            )
            if rows
            else None
        ),
    }
    path = Path("metrics/chemistry.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
