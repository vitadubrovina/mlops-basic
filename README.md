# MLOps Basics — ДЗ №1–11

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

Генератор позволяет воспроизвести пайплайн в свежем клоне без DVC remote.

```bash
uv sync --locked
uv run --locked python -m mlops_basic.chem_pipeline.generate
uv run --locked dvc repro summarize
uv run --locked dvc dag summarize
uv run --locked dvc status summarize
```

Для обмена DVC-объектами создайте папку `mlops-basic-dvc-remote` рядом с
репозиторием. Настройте remote в каждой копии, из которой нужен доступ
к этой папке. Для Windows используйте короткий путь к клону и указывайте
remote относительным путём, если родительские каталоги содержат кириллицу.

```bash
uv run --locked dvc remote add --local --default local-store ../mlops-basic-dvc-remote
uv run --locked dvc add data/raw/solutions.csv
uv run --locked dvc push
# В отдельном клоне с тем же remote
uv run --locked dvc pull
```

При настройках из Git осталось 6 из 8 строк. Среднее количество вещества
составило 0,9167 моль, средняя концентрация — 1,6667 моль/л.
После правки `params.yaml` и повторного запуска `dvc repro` эти команды
покажут изменения относительно Git.

```bash
uv run --locked dvc params diff
uv run --locked dvc metrics diff
```

Повторный `repro` пропустил все стадии. При округлении до двух знаков
выполнился только `summarize`. При повышении порога массы с 9 до 18 г
выполнились все три стадии и осталось 4 строки. В двух чистых клонах
загрузка через `dvc pull` и генерация без remote дали одинаковый MD5
исходного CSV.

## ДЗ №4. Классификация Iris

MLP 4 → 16 → 3 обучается на CPU. Iris делится на 120 обучающих
и 30 тестовых объектов с сохранением пропорций классов. Среднее и
масштаб признаков вычисляются по обучающей выборке и сохраняются
вместе с весами в `artifacts/iris-model.pt`.

```bash
uv sync --locked
uv run --locked python -m mlops_basic.iris.train --epochs 80 --batch-size 16 --learning-rate 0.01 --hidden-size 16 --seed 42
```

Этот запуск дал accuracy 96,67% (29 из 30), test loss 0,0665
и снижение train loss с 0,9196 в первой эпохе до 0,0391 в последней.
Флаг `--output` позволяет изменить путь к файлу модели.

Прошли 51 тест, из них 35 для Iris. Покрытие строк ML-модулей —
100% с учётом процессов, в которых выполняются smoke- и e2e-тесты CLI.
Команда ниже проверяет порог покрытия в 90%.

```bash
uv run --locked pytest --cov=mlops_basic.iris.data --cov=mlops_basic.iris.model --cov=mlops_basic.iris.train --cov-report=term-missing --cov-fail-under=90
```

## ДЗ №5. MLflow

В первом терминале запустите сервер. SQLite и артефакты хранятся в `artifacts/`.

```powershell
uv sync --locked
New-Item -ItemType Directory -Force artifacts/mlflow
uv run --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///artifacts/mlflow/tracking.db --artifacts-destination artifacts/mlflow/store
```

Во втором терминале выполните сравнение на фиксированном разбиении 90/30/30.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
uv run --locked python -m mlops_basic.iris.tracking --name short --epochs 7 --learning-rate 0.005 --hidden-size 8
uv run --locked python -m mlops_basic.iris.tracking --name baseline --epochs 20
uv run --locked python -m mlops_basic.iris.tracking --name fast --epochs 35 --learning-rate 0.02
uv run --locked python -m mlops_basic.iris.tracking --compare
```

В [MLflow](http://127.0.0.1:5000) откройте `iris-validation`, отметьте три
запуска и нажмите **Compare**. В каждом запуске доступны параметры, метрики
по эпохам, график, модель со стандартизацией и хеши данных и разбиения
вместе с SHA коммита.

| Запуск | Validation accuracy | Validation loss |
|---|---:|---:|
| short | 80,00% | 0,6017 |
| baseline | 90,00% | 0,2003 |
| fast | 93,33% | 0,2370 |

По accuracy на validation выбран `fast`. На отложенном test он получил 90,00%
accuracy и loss 0,1723. При равной accuracy используется меньший validation loss.

## ДЗ №6. DVC Experiments

При работающем MLflow из ДЗ №5 запустите три конфигурации и примените
лучшую по validation accuracy. Параметры находятся в `params.yaml`.

```powershell
uv run --locked dvc exp run profile_iris -n seq-short -S iris.epochs=7 -S iris.learning_rate=0.005 -S iris.hidden_size=8
uv run --locked dvc exp run profile_iris -n seq-base -S iris.epochs=20 -S iris.learning_rate=0.01 -S iris.hidden_size=16
uv run --locked dvc exp run profile_iris -n seq-fast -S iris.epochs=35 -S iris.learning_rate=0.02 -S iris.hidden_size=16
uv run --locked dvc exp show --no-pager
uv run --locked dvc exp apply seq-fast
```

В Windows фоновый воркер не запустился. В переднем плане он принял
три задачи, но DVC завершил их с `UnicodeEncodeError`, копируя локальный
remote с кириллическим путём. Поэтому эксперименты выполнены последовательно.

| Эксперимент | Validation accuracy | Validation loss | мс/батч | Аллокации, байт |
|---|---:|---:|---:|---:|
| seq-short | 80,00% | 0,6017 | 0,1080 | 3240 |
| seq-base | 90,00% | 0,2003 | 0,1025 | 5160 |
| seq-fast | 93,33% | 0,2370 | 0,1057 | 5160 |

Время усреднено по 100 CPU-прогонам батча из 30 объектов. Память —
сумма положительных собственных аллокаций CPU-операторов за батч.
У `seq-fast` в Chrome Trace 42 события. Для Perfetto используйте
`artifacts/dvc/profile/trace.json`. MLflow хранит запуски в `iris-dvc`.

## ДЗ №7. Model Registry и ONNX

После экспериментов ДЗ №6 зарегистрируйте две лучшие модели из `iris-dvc`,
затем экспортируйте применённую конфигурацию `seq-fast`.

```powershell
uv run --locked python -m mlops_basic.iris.registry
uv run --locked dvc repro export_iris
uv venv --python 3.12 artifacts/onnx-runtime-only
uv pip install --python artifacts/onnx-runtime-only/Scripts/python.exe onnxruntime==1.32.0
& artifacts/onnx-runtime-only/Scripts/python.exe -I src/mlops_basic/iris/inference.py artifacts/dvc/export/iris.onnx 5.1 3.5 1.4 0.2
```

В локальном Registry зарегистрированы версии 1 (`seq-base`, 90,00%)
и 2 (`seq-fast`, 93,33% validation accuracy). Загрузки `models:/iris-mlp/2`
и `models:/iris-mlp@champion` дали одинаковые предсказания.

ONNX включает стандартизацию исходных признаков и поддерживает переменный
размер батча. Для батчей 1, 4 и 30 максимальное расхождение логитов
PyTorch и ONNX Runtime составило 9,54×10⁻⁷. Предсказанные классы совпали.

## ДЗ №8. Docker

Соберите два образа и передайте ONNX через именованный том.
В образе инференса используется только группа зависимостей `serve`.

```powershell
docker build --progress=plain -t mlops-iris-train:local -f Dockerfile.train .
docker build --progress=plain -t mlops-iris-inference:local -f Dockerfile.inference .
docker image inspect --format '{{.Size}}' mlops-iris-train:local mlops-iris-inference:local
docker volume create mlops-iris-model
docker run --rm -v mlops-iris-model:/models mlops-iris-train:local
docker run --rm -p 127.0.0.1:8000:8000 -v mlops-iris-model:/models:ro mlops-iris-inference:local
```

В другом терминале проверьте готовность и предсказание.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body '{"features":[5.1,3.5,1.4,0.2]}'
```

Оба образа собраны на Docker Engine 29.10.1 (`desktop-linux`).
`docker image inspect` показал 2 242 613 207 байт для обучения и
380 279 292 байта для инференса. При повторной сборке BuildKit отметил
`CACHED` для 11 шагов обучения и 9 шагов инференса, включая установку uv-зависимостей.
В контейнере обучение создало `/models/iris.onnx` с test accuracy 96,67%.
HTTP вернул `ok` и классы 0 и 2. В образе инференса проверено отсутствие
PyTorch, MLflow, scikit-learn, matplotlib и пакета `onnx`.

## ДЗ №9. Docker Compose

Compose запускает MLflow, ждёт его готовности, выполняет обучение и
запускает инференс после успешного выхода обучения. Внутри сети обучение
обращается к `http://mlflow:5000`. Том `tracking` хранит SQLite и артефакты,
а `models` передаёт модель в инференс с доступом на чтение.

```powershell
$env:MLFLOW_GIT_COMMIT = git rev-parse HEAD
docker compose up --build -d --wait --wait-timeout 240
docker compose ps -a
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body '{"features":[5.1,3.5,1.4,0.2]}'
docker compose up -d --wait --force-recreate --no-deps inference mlflow
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body '{"features":[5.1,3.5,1.4,0.2]}'
```

Для разработки используйте overlay с autoreload:

```powershell
docker compose -f compose.yaml -f compose.dev.yaml up --build -d
```

В [MLflow Compose](http://127.0.0.1:5001) результаты обучения появятся в `iris-compose`.
`docker compose down` остановит сервисы и сохранит именованные тома.
Проверено на Docker Compose v5.8.1. После готовности MLflow обучение
завершилось с кодом 0, а инференс прошёл healthcheck и вернул классы 0 и 2.
Validation accuracy составила 93,33%, validation loss — 0,2370.
После пересоздания контейнеров сохранились SHA-256 файла ONNX, тот же
запуск в SQLite и артефакты MLflow. В dev-режиме изменение времени записи
`api.py` вызвало autoreload, после которого HTTP-предсказания прошли.

## ДЗ №10. Kubernetes в kind

Остановите Compose командой `docker compose -p iris-hw9 down`.
Именованные тома понадобятся для сборки двух версий модели. Создайте
один кластер `iris-lab`. Хранилище для следующего задания находится
в игнорируемой папке репозитория.

```powershell
$work = Join-Path (Get-Location) 'artifacts/kind'
$storage = (Join-Path $work 'storage').Replace('\', '/')
$env:TEMP = Join-Path $work 'tmp'
$env:TMP = $env:TEMP
$env:KUBECONFIG = Join-Path $work 'kubeconfig'
New-Item -ItemType Directory -Force $work,$storage,$env:TEMP | Out-Null
@"
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: '$storage'
        containerPath: /var/local/iris
"@ | Set-Content -Encoding utf8 "$work/cluster.yaml"
kind create cluster --name iris-lab --image kindest/node:v1.37.0 --config "$work/cluster.yaml" --kubeconfig $env:KUBECONFIG
```

Для v1 используйте ONNX после отдельного Docker-обучения из ДЗ №8,
для v2 — ONNX из тома Compose. При необходимости подставьте имена
своих томов. Базовый образ инференса собирается по инструкциям ДЗ №8.

```powershell
$sources = @{v1='mlops-iris-model'; v2='iris-hw9_models'}
foreach ($version in 'v1','v2') {
    $dir = Join-Path $work "models/$version"
    New-Item -ItemType Directory -Force $dir | Out-Null
    docker run --rm --user 0:0 --entrypoint python -v "$($sources[$version]):/models:ro" --mount "type=bind,source=$dir,target=/out" mlops-iris-inference:local -c "from shutil import copyfile; copyfile('/models/iris.onnx','/out/iris.onnx')"
    docker build -f k8s/Dockerfile.model -t "mlops-iris-kind:$version" $dir
}
kind load docker-image mlops-iris-kind:v1 mlops-iris-kind:v2 --name iris-lab
kubectl apply -f k8s/iris.yaml
kubectl rollout status deployment/iris
kubectl run iris-client --image=mlops-iris-kind:v1 --image-pull-policy=Never --restart=Never --command -- python -c "import time; time.sleep(36000)"
kubectl wait pod/iris-client --for=condition=Ready
kubectl exec iris-client -- python -c "from urllib.request import urlopen; print(urlopen('http://iris/health').read())"
kubectl delete pod (kubectl get pod -l app=iris -o jsonpath='{.items[0].metadata.name}')
kubectl scale deployment/iris --replicas=5
kubectl rollout status deployment/iris
```

В отдельном терминале с тем же `KUBECONFIG` запустите
`Get-Content -Raw k8s/rollout_probe.py | kubectl exec -i iris-client -- python -u -`.
После `PROBE_STARTED` выполните команды обновления и отката.
Клиент обращается к ClusterIP из отдельного Pod, поэтому запросы
распределяются через Service.

```powershell
kubectl set image deployment/iris inference=mlops-iris-kind:v2
kubectl rollout status deployment/iris
kubectl exec iris-client -- touch /tmp/rollout-complete
kubectl get pods -l app=iris -o wide
kubectl rollout undo deployment/iris
kubectl rollout status deployment/iris
```

На одном узле Kubernetes v1.37.0 при локальном запуске API вернул HTTP 200
и классы 0 и 2. Удалённый Pod был заменён, затем число готовых реплик
выросло с 3 до 5. При переходе на v2 с `maxUnavailable: 0` через Service
прошло 408 запросов, один завершился ошибкой. После обновления были
готовы 5 Pod с v2, после rollback — 5 с v1. Контрольные суммы ONNX
в Pod различались между версиями. После отката Service снова вернул
HTTP 200 и классы 0 и 2.

Чтобы приостановить работу кластера, выполните
`docker stop iris-lab-control-plane`. Для продолжения используйте
`docker start iris-lab-control-plane`. Команда `kind delete cluster --name iris-lab`
удаляет ресурсы и данные самого кластера. Перед удалением сохраните нужные
данные. Папка `artifacts/kind/storage` на хосте и тома Compose сохраняются.

## ДЗ №11. ConfigMap, Secret и постоянный том

Используйте тот же кластер и `KUBECONFIG`. Статический PV использует
StorageClass `iris-local` и папку `artifacts/kind/storage` на хосте.
InitContainer копирует модель v2 в PVC при первом запуске. FastAPI
читает модель из тома и параметры из ConfigMap.

```powershell
docker build -f k8s/Dockerfile.config -t mlops-iris-kind:config .
kind load docker-image mlops-iris-kind:config --name iris-lab
kubectl apply -f k8s/config.yaml
$bytes = [byte[]]::new(32)
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
$key = [Convert]::ToBase64String($bytes)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($key))
@{apiVersion='v1'; kind='Secret'; metadata=@{name='iris-api'; namespace='iris-config'}; type='Opaque'; data=@{key=$encoded}} |
    ConvertTo-Json -Compress -Depth 4 | kubectl create -f -
Remove-Variable bytes,key,encoded
kubectl apply -f k8s/configured-iris.yaml
kubectl -n iris-config rollout status deployment/iris
kubectl -n iris-config get pvc
```

Для HTTP-проверки запустите в одном терминале
`kubectl -n iris-config port-forward svc/iris 18082:80`. В другом
терминале с тем же kubeconfig выполните следующие команды.

```powershell
$encoded = kubectl -n iris-config get secret iris-api -o 'jsonpath={.data.key}'
$key = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded))
$url = 'http://127.0.0.1:18082/predict'
$body = '{"features":[5.1,3.5,1.4,0.2]}'
try { Invoke-WebRequest -UseBasicParsing $url -Method Post -ContentType application/json -Body $body }
catch { [int]$_.Exception.Response.StatusCode }
$answer = Invoke-WebRequest -UseBasicParsing $url -Method Post -ContentType application/json -Body $body -Headers @{'X-API-Key'=$key}
$answer.Content
$answer.Headers['X-Model-Version']
Remove-Variable key,encoded
```

Сравните SHA-256 до и после замены Pod. Для проверки новой настройки
перезапустите Deployment после изменения ConfigMap и заново откройте
port-forward.

```powershell
kubectl -n iris-config exec deployment/iris -- sha256sum /models/iris.onnx
kubectl -n iris-config delete pod (kubectl -n iris-config get pod -l app=iris -o jsonpath='{.items[0].metadata.name}')
kubectl -n iris-config wait pod -l app=iris --for=condition=Ready
kubectl -n iris-config exec deployment/iris -- sha256sum /models/iris.onnx
kubectl -n iris-config create configmap iris-settings --from-literal=IRIS_MODEL_PATH=/models/iris.onnx --from-literal=IRIS_MODEL_VERSION=v2-configured --dry-run=client -o yaml | kubectl apply -f -
kubectl -n iris-config rollout restart deployment/iris
kubectl -n iris-config rollout status deployment/iris
kubectl -n iris-config scale deployment/iris --replicas=3
kubectl -n iris-config wait pod -l app=iris --for=condition=Ready
kubectl -n iris-config get pods
kubectl -n iris-config get events --field-selector reason=FailedCreate
kubectl -n iris-config scale deployment/iris --replicas=1
```

На рабочем кластере `/health` вернул HTTP 200, `/predict` без ключа и с
неверным ключом вернул 401, с верным — 200. PVC перешёл в `Bound`.
После замены Pod init-контейнер повторно использовал файл с SHA-256
`44ee8d6b0403453c1343621863eab061e83bc4ced3c277ab3c1d61d1316d8d30`.
Заголовок `X-Model-Version` изменился с `v2` на `v2-configured` после
обновления ConfigMap. API-сервер применил значения LimitRange по умолчанию.
При запросе трёх реплик квота допустила два готовых Pod, а ReplicaSet
зарегистрировал `FailedCreate` из-за `iris-budget`. После проверки
Deployment вернули к одной реплике.

## Проверки

После ДЗ №11 прошли 59 тестов, Ruff, проверка форматирования и ty.

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check
```
