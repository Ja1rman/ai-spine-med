# Запуск исследовательского сайта

Подготовлен сайт для просмотра МРТ поясничного отдела, загрузки сагиттальной T2-серии в ZIP и заполнения клинического эпизода PSP. Для L4–L5 и L5–S1 отображается оценка центрального стеноза или статус «Не оценено». При включённом дополнительном модуле доступны контур и измерения морфологии диска. В PSP предусмотрены анкета, карта симптомов, ручной осмотр, сводка и экспорт JSON.

## Локальный пример

Команда выполняется из корня репозитория с Python 3.11 или 3.12.

```bash
PYTHONPATH=src python3 -m ai_spine_med.review_demo --output /tmp/ai-spine-review-demo
```

После запуска в терминале выводится локальная ссылка на вымышленный эпизод PSP. Для примера достаточно стандартной библиотеки Python. Сервер слушает `127.0.0.1:8768`. При занятом порте можно указать `--port 8769`. Для нового запуска указывается новый каталог вывода. Остановка сервера выполняется через `Ctrl+C`.

Для прогона примера через техническое согласование используется `--fusion-route mfe`. Маршрут виден в манифесте модулей.

## Запуск с моделью МРТ

Для просмотра выборки требуется подготовленный пакет экспорта, а для обработки загрузок — кеш SpineNet и три головы `head.pt` с исходными `manifest.json` и `summary.json`. Исходные компоненты загружаются командой `ai-spine fetch-assets`. Подготовка данных и обучение голов описаны в [протоколе эксперимента](experiment.md) и [отчёте по дообучению](fine-tuning.md). Для повторной сборки пакета просмотра потребуются локальные артефакты валидации и предыдущий пакет. Команда и расположение файлов приведены в [инструкции экспорта](review-site.md#пересобрать-подборку).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

export REVIEW_ROOT=/absolute/path/to/review-package
export REVIEW_UPLOAD_ROOT=/absolute/path/to/private-uploads
export REVIEW_MODEL_CACHE=/absolute/path/to/.cache
export REVIEW_INFERENCE_HEADS='["/absolute/path/to/head-v1/runs/seed-42/head.pt","/absolute/path/to/head-v1/runs/seed-2024/head.pt","/absolute/path/to/head-v1/runs/seed-3407/head.pt"]'
export REVIEW_ORIGIN=http://127.0.0.1:8768
export REVIEW_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
printf '%s/r/%s/\n' "$REVIEW_ORIGIN" "$REVIEW_TOKEN"
ai-spine-review --port 8768
```

В `REVIEW_ROOT` должен находиться пакет с подкаталогом `site/` и файлом `private-source-index.json`. Хранилище загрузок и база PSP располагаются за пределами `site/`. По умолчанию база PSP создаётся в `$REVIEW_UPLOAD_ROOT/.psp`. Для отдельных эпизодов без анализа можно указать `REVIEW_PSP_ROOT` и оставить `REVIEW_UPLOAD_ROOT` незаданным. `REVIEW_ORIGIN` должен совпадать с адресом браузера, включая схему и порт. Рабочая ссылка даёт доступ к сохранённым исследованиям и эпизодам, поэтому хранится отдельно от репозитория.

В загрузку передаётся ZIP **одной обезличенной сагиттальной T2-серии** в DICOM. Для подготовки набора используются [данные RSNA LumbarDISC](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/data) с доступом по [условиям конкурса](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/rules). Снимки, исходные архивы и веса в репозитории не размещаются. Результаты предназначены для исследовательского сравнения.

## Исходники и подключение модулей

| Где | Что находится |
| --- | --- |
| [`src/ai_spine_med/review_web/`](../src/ai_spine_med/review_web/) | Интерфейс МРТ и PSP, общая навигация и отдельная страница демонстрационной сводки |
| [`review_server.py`](../src/ai_spine_med/review_server.py), [`review_modules/`](../src/ai_spine_med/review_modules/) | HTTP-сервер, реестр возможностей и адаптеры модулей |
| [`review_uploads.py`](../src/ai_spine_med/review_uploads.py), [`psp.py`](../src/ai_spine_med/psp.py) | Очередь обработки исследований и хранилище клинических эпизодов |
| [`deploy/review/`](../deploy/review/) | Конфигурации Docker Compose, образ CPU и шаблон раздачи публичного примера |

Текущий состав доступен по `GET api/modules` относительно закрытой ссылки, факты эпизода — по `GET api/psp/episodes/{id}/evidence`. Маршрут обработки фактов выбирается переменной `REVIEW_FUSION_ROUTE` со значением `direct` или `mfe`. [Архитектура модулей](site-architecture.md).

Основная модель основана на [SpineNet](https://github.com/rwindsor1/SpineNet). Для морфологии подключён [Disc Morphology CLI](https://github.com/ndreuu/disc-morphology-cli) с закреплённой ревизией. Подготовка весов и подключение модуля к Docker приведены в [описании интеграции](disc-morphology-module.md).

Для контейнерного запуска из корня репозитория собирается CPU-образ `docker build -t ai-spine-review:v13 -f deploy/review/Dockerfile .`. В отдельном каталоге развёртывания размещаются `compose.yaml`, `review.env` с `REVIEW_ORIGIN` и локально сгенерированным `REVIEW_TOKEN`, а также каталоги `package/`, `models/` и `uploads/`. Пользователю контейнера с UID 1000 предоставляется чтение пакета и моделей, а также запись в `uploads/`. Из каталога развёртывания выполняется `docker compose up -d`. Порт по умолчанию опубликован на loopback. Точные пути к кешу и весам заданы в [Compose-конфигурации](../deploy/review/compose.yaml).

[Публичная демонстрационная сводка](http://185.65.200.171/demo/) доступна по отдельному адресу.
