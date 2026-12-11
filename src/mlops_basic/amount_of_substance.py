"""Расчёт количества вещества по массе и молярной массе."""

import argparse
from math import isfinite


def amount_of_substance(mass_g: float, molar_mass_g_per_mol: float) -> float:
    """Вернуть количество вещества в молях."""
    if not isfinite(mass_g) or mass_g < 0:
        raise ValueError("Масса должна быть конечной и неотрицательной.")
    if not isfinite(molar_mass_g_per_mol) or molar_mass_g_per_mol <= 0:
        raise ValueError("Молярная масса должна быть конечной и положительной.")
    return mass_g / molar_mass_g_per_mol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mass_g", type=float, help="масса вещества в граммах")
    parser.add_argument(
        "molar_mass_g_per_mol", type=float, help="молярная масса в г/моль"
    )
    args = parser.parse_args()
    try:
        result = amount_of_substance(args.mass_g, args.molar_mass_g_per_mol)
    except ValueError as error:
        parser.error(str(error))
    print(f"{result:g} моль")


if __name__ == "__main__":
    main()
