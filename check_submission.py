
import csv
from collections import Counter

import numpy as np

from i2i_lib import load_base
from predict import load_requests


PROJECT = r"X:\project_non\bootcamp_w1_2027"
OUT = PROJECT + r"\out"


def main():
    print("Загрузка каталога...")
    base = load_base()

    mc_code = np.unique(base["mc"], return_inverse=True)[1]
    reg_code = np.unique(base["reg"], return_inverse=True)[1]
    item_ids = base["item_ids"]

    datasets = [
        ("requests", "answer.csv"),
        ("requests_extra", "answer_extra.csv"),
    ]

    all_ok = True

    for name, filename in datasets:
        print(f"\n{'=' * 50}")
        print(f"Проверка {filename}")
        print("=" * 50)

        reqs = load_requests(base, name)
        expected_ids = reqs["request_id"]
        anchors = reqs["anchor"]

        path = OUT + "\\" + filename

        errors = Counter()
        lengths = Counter()
        rows = 0

        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)

            if reader.fieldnames != ["request_id", "item_ids"]:
                raise ValueError(
                    f"Неправильный заголовок {filename}: "
                    f"{reader.fieldnames}"
                )

            for i, row in enumerate(reader):
                rows += 1

                # Проверяем количество строк
                if i >= len(expected_ids):
                    errors["extra_rows"] += 1
                    continue

                # Проверяем порядок request_id
                if str(row["request_id"]) != str(expected_ids[i]):
                    errors["wrong_request_order"] += 1

                # Читаем рекомендации
                try:
                    items = [
                        int(x)
                        for x in row["item_ids"].split()
                    ]
                except ValueError:
                    errors["invalid_item_id"] += 1
                    continue

                lengths[len(items)] += 1

                # Не больше 10 рекомендаций
                if len(items) > 10:
                    errors["too_many"] += 1

                # Нет дубликатов
                if len(items) != len(set(items)):
                    errors["duplicates"] += 1

                anchor = int(anchors[i])

                # Проверяем каждое объявление
                for item_id in items:
                    idx = np.searchsorted(item_ids, item_id)

                    # Существует ли объявление
                    if (
                        idx >= len(item_ids)
                        or item_ids[idx] != item_id
                    ):
                        errors["unknown_items"] += 1
                        continue

                    # Не рекомендуем якорь
                    if idx == anchor:
                        errors["anchor"] += 1

                    # Та же микрокатегория
                    if mc_code[idx] != mc_code[anchor]:
                        errors["wrong_microcat"] += 1

                    # Тот же регион
                    if reg_code[idx] != reg_code[anchor]:
                        errors["wrong_region"] += 1

        # Проверяем количество строк
        if rows != len(expected_ids):
            errors["wrong_row_count"] += 1

        print(f"Ожидалось запросов: {len(expected_ids)}")
        print(f"Строк в CSV:        {rows}")

        print("\nРаспределение количества рекомендаций:")
        for n in range(11):
            print(f"  {n}: {lengths[n]}")

        print("\nОшибки:")
        if errors:
            for error, count in sorted(errors.items()):
                print(f"  {error}: {count}")
            all_ok = False
        else:
            print("  Нет")

        if not errors:
            print("\nРезультат: OK")
        else:
            print("\nРезультат: FAILED")

    print(f"\n{'=' * 50}")
    print("ОБЩИЙ РЕЗУЛЬТАТ")
    print("=" * 50)

    if all_ok:
        print("Обе выгрузки прошли все проверки.")
    else:
        print("Есть ошибки. Выгрузки пока не готовы.")


if __name__ == "__main__":
    main()
