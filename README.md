# MLOps Basics — ДЗ №1–2

- ДЗ №1. Публичный репозиторий с Python-проектом `mlops-basic`,
  структурой `src` и зависимостями, зафиксированными в `uv.lock`.
- ДЗ №2. Два расчёта в ветках `feature/amount-of-substance` и
  `feature/molar-concentration`. Каждая ветка вливается в `main`
  через отдельный Pull Request с merge commit.

## Установка и запуск

Понадобятся Python 3.12 и uv. Количество вещества рассчитывается по формуле
`n = m / M`, где масса `m` указана в г, а молярная масса `M` — в г/моль.
Молярная концентрация рассчитывается по формуле `c = n / V`, где `n` указано
в молях, а объём раствора `V` — в литрах.

```bash
uv sync --locked
uv run --locked python -m mlops_basic.amount_of_substance 36 18  # 2 моль
uv run --locked python -m mlops_basic.molar_concentration 2 0.5  # 4 моль/л
```

## Проверки

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check
```
