# Avito Data Science Bootcamp 2027

Рекомендательная система объявлений для задачи Avito Data Science Bootcamp 2027.

Для каждого запроса система формирует до 10 рекомендаций объявлений, по которым пользователь с наибольшей вероятностью свяжется с продавцом.

## Результат

- **NDCG@10 на тестовой выборке Stepik:** 0.10804
- **Модель ранжирования:** LightGBM LambdaRank
- **Количество признаков:** 47
- **Генерация кандидатов:** item-to-item co-occurrence, co-occurrence по сообщениям, недавние просмотры, текущая сессия и популярность в категории и регионе.

## Структура проекта

- `config.py` — централизованная конфигурация путей.
- `prep_cache.py` — подготовка базовых массивов и индексов.
- `i2i_lib.py` — базовые операции и работа с разреженными матрицами.
- `make_requests.py` — построение запросов и целевых меток.
- `pipeline.py` — генерация кандидатов и признаков.
- `build_window.py` — подготовка обучающих и валидационных окон.
- `train_rank.py` — обучение модели ранжирования.
- `predict.py` — генерация рекомендаций.
- `check_submission.py` — проверка итоговых файлов.
- `REPORT.md` — подробное описание решения и экспериментов.

## Требования

- Python 3.10+
- NumPy 1.26.4
- SciPy 1.13.1
- Polars 2.0.0
- LightGBM 4.7.0

Установка зависимостей:

```bash
pip install -r requirements.txt
```

## Подготовка данных

Положите файлы датасета в отдельную папку. Ожидаются:

- `catalog.parquet`
- `history.parquet`
- `requests.parquet`
- `requests_extra.parquet`

Укажите путь к папке с данными через переменную окружения `AVITO_DATA_DIR`.

Windows CMD:

```cmd
set AVITO_DATA_DIR=X:\path\to\public_dataset
```

Linux / macOS:

```bash
export AVITO_DATA_DIR=/path/to/public_dataset
```

По умолчанию проект ищет данные в папке `data` внутри корня проекта.

## Запуск

Все команды выполняются из корневой папки проекта.

1. Подготовка базового кэша:

```bash
python prep_cache.py
```

2. Построение обучающих окон:

```bash
python build_window.py --day 8 --tag w8
python build_window.py --day 15 --tag w15
python build_window.py --day 22 --tag w22
```

3. Обучение модели:

```bash
python train_rank.py --train w8 w15 --eval w22 --out ranker.txt
```

4. Генерация рекомендаций:

```bash
python predict.py --model ranker.txt
```

5. Проверка submission:

```bash
python check_submission.py
```

Кэш, обученная модель и результаты сохраняются в локальных директориях проекта. Их содержимое не требуется загружать в Git.

## Воспроизводимость

Пути к кэшу и результатам определяются относительно расположения проекта. Путь к датасету можно переопределить через `AVITO_DATA_DIR`.

Список зависимостей зафиксирован в `requirements.txt`.