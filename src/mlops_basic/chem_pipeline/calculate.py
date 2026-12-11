from pathlib import Path

from mlops_basic.amount_of_substance import amount_of_substance
from mlops_basic.chem_pipeline.csv_io import read_rows, write_rows
from mlops_basic.molar_concentration import molar_concentration


def main() -> None:
    columns, rows = read_rows(Path("data/processed/filtered.csv"))
    for row in rows:
        amount = amount_of_substance(
            float(row["mass_g"]), float(row["molar_mass_g_per_mol"])
        )
        concentration = molar_concentration(amount, float(row["volume_l"]))
        row.update(amount_mol=str(amount), concentration_mol_per_l=str(concentration))
    columns.extend(["amount_mol", "concentration_mol_per_l"])
    write_rows(Path("data/processed/calculated.csv"), columns, rows)


if __name__ == "__main__":
    main()
