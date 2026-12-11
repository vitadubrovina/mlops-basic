import pytest

from mlops_basic.amount_of_substance import amount_of_substance


@pytest.mark.parametrize(("mass_g", "expected"), [(36.0, 2.0), (0.0, 0.0), (9.0, 0.5)])
def test_amount_of_substance(mass_g: float, expected: float) -> None:
    assert amount_of_substance(mass_g, 18.0) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("mass_g", "molar_mass_g_per_mol"),
    [
        (-1.0, 18.0),
        (float("nan"), 18.0),
        (36.0, 0.0),
        (36.0, -18.0),
        (36.0, float("inf")),
    ],
)
def test_amount_of_substance_rejects_invalid_input(
    mass_g: float, molar_mass_g_per_mol: float
) -> None:
    with pytest.raises(ValueError):
        amount_of_substance(mass_g, molar_mass_g_per_mol)
