import pytest

from mlops_basic.molar_concentration import molar_concentration


@pytest.mark.parametrize(
    ("amount_mol", "volume_l", "expected"),
    [(2.0, 0.5, 4.0), (0.0, 1.0, 0.0), (0.5, 2.0, 0.25)],
)
def test_molar_concentration(
    amount_mol: float, volume_l: float, expected: float
) -> None:
    assert molar_concentration(amount_mol, volume_l) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("amount_mol", "volume_l"),
    [(-1.0, 1.0), (float("inf"), 1.0), (2.0, 0.0), (2.0, -1.0), (2.0, float("nan"))],
)
def test_molar_concentration_rejects_invalid_input(
    amount_mol: float, volume_l: float
) -> None:
    with pytest.raises(ValueError):
        molar_concentration(amount_mol, volume_l)
