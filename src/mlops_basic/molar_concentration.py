"""Расчёт молярной концентрации раствора."""

import argparse
from math import isfinite


def molar_concentration(amount_mol: float, volume_l: float) -> float:
    """Вернуть молярную концентрацию в моль/л."""
    if not isfinite(amount_mol) or amount_mol < 0:
        raise ValueError("Количество вещества должно быть конечным и неотрицательным.")
    if not isfinite(volume_l) or volume_l <= 0:
        raise ValueError("Объём раствора должен быть конечным и положительным.")
    return amount_mol / volume_l


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("amount_mol", type=float, help="количество вещества в молях")
    parser.add_argument("volume_l", type=float, help="объём раствора в литрах")
    args = parser.parse_args()
    try:
        result = molar_concentration(args.amount_mol, args.volume_l)
    except ValueError as error:
        parser.error(str(error))
    print(f"{result:g} моль/л")


if __name__ == "__main__":
    main()
