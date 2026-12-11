# MLOps Basics — ДЗ №1–3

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

## ДЗ №3. DVC-пайплайн растворов

`filter` оставляет строки с массой от `filter.min_mass_g` включительно.
`calculate` вызывает функции из ДЗ №1–2. `summarize` сохраняет число строк
и средние значения в `metrics/chemistry.json`. Точность округления задаёт
`summary.decimal_places` в `params.yaml`.

Из свежего клона без DVC remote выполните:

```bash
uv sync --locked
uv run --locked python -m mlops_basic.chem_pipeline.generate
uv run --locked dvc repro
uv run --locked dvc dag
uv run --locked dvc status
```

Для обмена DVC-объектами создайте папку `mlops-basic-dvc-remote` рядом с
репозиторием. Настройте remote в каждой копии, из которой нужен доступ
к этой папке. В Windows относительный путь также подходит для каталогов
с кириллицей в родительском пути.

```bash
uv run --locked dvc remote add --local --default local-store ../mlops-basic-dvc-remote
uv run --locked dvc add data/raw/solutions.csv
uv run --locked dvc push
# В отдельном клоне с тем же remote
uv run --locked dvc pull
```

При настройках из Git осталось 6 из 8 строк. Среднее количество вещества
составило 0,9167 моль, средняя концентрация — 1,6667 моль/л.
Изменения относительно Git можно увидеть после правки `params.yaml`
и повторного запуска `dvc repro`:

```bash
uv run --locked dvc params diff
uv run --locked dvc metrics diff
```

## Проверки

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check
```
