"""Воссоздаёт синтетический CSV с исходными данными."""

import csv
from pathlib import Path


def main() -> None:
    path = Path("data/raw/solutions.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("mass_g", "molar_mass_g_per_mol", "volume_l"))
        writer.writerows(
            [
                (0, 18, 1),
                (5, 25, 0.5),
                (9, 18, 0.25),
                (12, 24, 0.75),
                (18, 18, 1),
                (24, 48, 0.2),
                (30, 30, 0.4),
                (36, 18, 1.5),
            ]
        )


if __name__ == "__main__":
    main()
