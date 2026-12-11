import argparse
from math import isfinite
from pathlib import Path

from mlops_basic.chem_pipeline.csv_io import read_rows, write_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Фильтрация растворов по массе")
    parser.add_argument("--min-mass-g", type=float, required=True)
    args = parser.parse_args()
    if not isfinite(args.min_mass_g) or args.min_mass_g < 0:
        parser.error("--min-mass-g должен быть конечным и неотрицательным")
    columns, rows = read_rows(Path("data/raw/solutions.csv"))
    filtered = [row for row in rows if float(row["mass_g"]) >= args.min_mass_g]
    write_rows(Path("data/processed/filtered.csv"), columns, filtered)


if __name__ == "__main__":
    main()
