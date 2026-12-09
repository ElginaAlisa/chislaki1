
import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from code import (
    count_naive,
    count_fastpow,
    count_iter,
    count_sp_naive,
    count_sp_fastpow,
    count_sp_iter,
    Yk,
    kappa_lab,
    sensitivity_details,
    cached_count,
    cached_sparse_count,
    sparse_operation_estimates,
)

from funcfortests import B_VALUES, SPARSE_B_VALUES


OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)


# Сохранение таблиц

def write_csv(filename, rows):
    if not rows:
        return

    path = OUTPUT_DIR / filename

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def _measure(function, a, b, c):
    import time

    start = time.perf_counter()
    function(a, b, c)

    return time.perf_counter() - start


def _format_time(value):
    return f"{value:.6f} с"


# ==================================================
# 1. ПОЛНЫЙ ДИАПАЗОН
# ==================================================

def run_full_correctness():
    tests = [
        (2, 7, 4),
        (2, 7, 3),
        (3, 11, 1),
        (0, 7, 0),
        (0, 7, 1),
    ]

    rows = []

    print("\nПроверка полного диапазона:")

    for a, b, c in tests:
        values = (
            count_naive(a, b, c),
            count_fastpow(a, b, c),
            count_iter(a, b, c),
        )

        equal = values[0] == values[1] == values[2]

        print(
            f"(a={a}, b={b}, c={c}): "
            f"naive={values[0]}, "
            f"fastpow={values[1]}, "
            f"iter={values[2]} -> "
            f"{'OK' if equal else 'ERROR'}"
        )

        rows.append({
            "a": a,
            "b": b,
            "c": c,
            "count_naive": values[0],
            "count_fastpow": values[1],
            "count_iter": values[2],
            "equal": equal,
        })

    write_csv("full_correctness.csv", rows)

    if not all(row["equal"] for row in rows):
        raise AssertionError(
            "Реализации полного диапазона расходятся"
        )

    assert count_iter(0, 7, 0) == 6

    print(
        "\nВ таблице PDF есть расхождение: для (3, 11, 1) "
        "указано 1, но по уравнению a^y mod b = c "
        "получается 3 (y=0, 5, 10)."
    )

    print("Для (0, 7, 0) правильный ответ — 6, а не 1.")


def run_full_timing():
    results = {
        "Naive": [],
        "Fastpow": [],
        "Iter": [],
    }

    print("\nЗамеры полного диапазона:")

    for b in B_VALUES:
        a, c = 2, 1

        print(f"b={b}")

        t_naive = _measure(count_naive, a, b, c)
        t_fast = _measure(count_fastpow, a, b, c)
        t_iter = _measure(count_iter, a, b, c)

        results["Naive"].append(t_naive)
        results["Fastpow"].append(t_fast)
        results["Iter"].append(t_iter)

        print(
            f"  naive={_format_time(t_naive)}, "
            f"fastpow={_format_time(t_fast)}, "
            f"iter={_format_time(t_iter)}"
        )

    ratio = (
        results["Naive"][-1]
        / max(results["Iter"][-1], 1e-15)
    )

    estimated_naive_100000 = (
        results["Naive"][-1] * (100000 / 10000) ** 2
    )

    print(
        f"\nПри b=10000 naive медленнее iter "
        f"примерно в {ratio:.2f} раза."
    )

    print(
        "Экстраполяция naive для b=100000: "
        f"около {estimated_naive_100000:.2f} с."
    )

    print(
        "Замер при b=100000 не проводится: "
        "квадратичная экстраполяция показывает "
        "время выше минуты."
    )

    rows = []

    for index, b in enumerate(B_VALUES):
        rows.append({
            "b": b,
            "naive_seconds": results["Naive"][index],
            "fastpow_seconds": results["Fastpow"][index],
            "iter_seconds": results["Iter"][index],
        })

    write_csv("full_timing.csv", rows)

    plt.figure(figsize=(9, 6))

    for name, times in results.items():
        plt.loglog(
            B_VALUES,
            times,
            marker="o",
            label=name
        )

    plt.xlabel("b")
    plt.ylabel("Время, секунды")
    plt.title("Полный диапазон: сравнение времени")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "full_timing.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 2. ЧУВСТВИТЕЛЬНОСТЬ ПОЛНОЙ МОДЕЛИ
# ==================================================

def run_full_sensitivity_tables():
    rows = []

    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):

                base = cached_count(a, b, c)

                c_plus = cached_count(
                    a, b, (c + 1) % b
                )

                a_plus = cached_count(
                    (a + 1) % b, b, c
                )

                a_minus = cached_count(
                    (a - 1) % b, b, c
                )

                b_plus = b + 1
                b_minus = b - 1

                bp_value = cached_count(
                    a % b_plus,
                    b_plus,
                    c % b_plus
                )

                bm_value = cached_count(
                    a % b_minus,
                    b_minus,
                    c % b_minus
                )

                rows.append({
                    "a": a,
                    "b": b,
                    "c": c,
                    "N(a,b,c)": base,
                    "N(a,b,(c+1) mod b)": c_plus,
                    "N((a+1) mod b,b,c)": a_plus,
                    "N((a-1) mod b,b,c)": a_minus,
                    "N(a mod (b+1),b+1,c mod (b+1))": bp_value,
                    "N(a mod (b-1),b-1,c mod (b-1))": bm_value,
                })

    write_csv(
        "full_perturbation_tables.csv",
        rows
    )

    print(
        f"Таблицы возмущений для b=7,11,13,17 "
        f"сохранены: {len(rows)} строк."
    )


def run_ten_kappa_points():
    points = [
        (2, 7, 1),
        (2, 7, 0),
        (3, 11, 2),
        (5, 13, 0),
        (2, 17, 3),
        (3, 7, 1),
        (5, 11, 4),
        (2, 13, 0),
        (3, 17, 5),
        (5, 7, 6),
    ]

    rows = []

    for a, b, c in points:
        n = cached_count(a, b, c)

        kappa = kappa_lab(
            a, b, c, cached_count
        )

        rows.append({
            "a": a,
            "b": b,
            "c": c,
            "N": n,
            "kappa_lab": kappa,
        })

    write_csv("ten_kappa_points.csv", rows)

    maximum = max(
        rows,
        key=lambda row: row["kappa_lab"]
    )

    print("\nЧисло обусловленности для 10 выбранных точек:")

    for row in rows:
        print(
            f"({row['a']}, {row['b']}, {row['c']}): "
            f"N={row['N']}, "
            f"kappa={row['kappa_lab']:.6g}"
        )

    print(
        "Максимум среди 10 точек: "
        f"({maximum['a']}, {maximum['b']}, "
        f"{maximum['c']}), "
        f"kappa={maximum['kappa_lab']:.6g}"
    )


def find_zero_to_positive_examples(limit=3):
    examples = []

    # Ищем три различные исходные точки.
    # Начинаем с b=7, чтобы не использовать только b=2.

    for b in range(7, 51):
        for a in range(b):
            for c in range(b):

                old_n = cached_count(a, b, c)

                if old_n != 0:
                    continue

                for detail in sensitivity_details(
                    a, b, c, cached_count
                ):

                    if detail["N_new"] > 0:

                        examples.append({
                            "a": a,
                            "b": b,
                            "c": c,
                            "perturbation": detail["perturbation"],
                            "a_new": detail["a_new"],
                            "b_new": detail["b_new"],
                            "c_new": detail["c_new"],
                            "N_old": detail["N_old"],
                            "N_new": detail["N_new"],
                            "S_strict": "infinity",
                            "S_regularized": detail["S_regularized"],
                        })

                        break

                if len(examples) >= limit:
                    return examples

    return examples


def run_zero_to_positive():
    examples = find_zero_to_positive_examples()

    write_csv(
        "zero_to_positive_examples.csv",
        examples
    )

    print("\nПримеры перехода N=0 в N>0:")

    for row in examples:
        print(
            f"p=({row['a']},{row['b']},{row['c']}), "
            f"{row['perturbation']} -> "
            f"p'=({row['a_new']},{row['b_new']},"
            f"{row['c_new']}), "
            f"N: {row['N_old']} -> {row['N_new']}, "
            f"S_regularized={row['S_regularized']:.6g}, "
            "S_strict=inf"
        )

    if len(examples) < 3:
        print("Внимание: найдено меньше трёх примеров.")


def run_small_model_research():
    histogram = Counter()

    total_zero = 0
    total_two_or_more = 0

    max_point = None
    max_kappa = -1.0

    stable_point = None

    fraction_rows = []

    print("\nМини-исследование для 2 <= b <= 50:")

    for b in range(2, 51):

        changed_points = 0
        points_for_b = b * b

        for a in range(b):
            for c in range(b):

                n = cached_count(a, b, c)

                histogram[n] += 1

                if n == 0:
                    total_zero += 1

                if n >= 2:
                    total_two_or_more += 1

                details = sensitivity_details(
                    a, b, c, cached_count
                )

                # Точка считается изменившейся,
                # если хотя бы одно из шести возмущений
                # меняет значение N.

                point_changed = any(
                    item["N_new"] != n
                    for item in details
                )

                if point_changed:
                    changed_points += 1

                kappa = max(
                    (
                        item["S_regularized"]
                        for item in details
                    ),
                    default=0.0,
                )

                if kappa > max_kappa:
                    max_kappa = kappa
                    max_point = (a, b, c)

                if stable_point is None and not point_changed:
                    stable_point = (a, b, c)

        fraction_rows.append({
            "b": b,
            "changed_points": changed_points,
            "total_points": points_for_b,
            "fraction": changed_points / points_for_b,
        })

    hist_rows = [
        {
            "N": n,
            "number_of_points": histogram[n]
        }
        for n in sorted(histogram)
    ]

    write_csv("N_histogram.csv", hist_rows)

    write_csv(
        "changed_fraction_by_b.csv",
        fraction_rows
    )

    print(f"Всего точек: {sum(histogram.values())}")
    print(f"Точек с N=0: {total_zero}")
    print(f"Точек с N>=2: {total_two_or_more}")

    print(
        f"Максимальная kappa={max_kappa:.6g} "
        f"в точке {max_point}"
    )

    print(
        "Точка, устойчивая ко всем допустимым "
        f"возмущениям: {stable_point}"
    )

    # Гистограмма распределения N

    plt.figure(figsize=(9, 6))

    values = sorted(histogram)
    counts = [
        histogram[value]
        for value in values
    ]

    plt.bar(values, counts)

    plt.xlabel("N(a,b,c)")
    plt.ylabel("Количество точек")
    plt.title("Распределение числа решений при b <= 50")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "N_histogram.png",
        dpi=300
    )

    plt.close()

    # Доля точек, для которых N изменяется
    # хотя бы при одном из шести возмущений

    plt.figure(figsize=(9, 6))

    plt.plot(
        [row["b"] for row in fraction_rows],
        [row["fraction"] for row in fraction_rows],
        marker="o",
    )

    plt.xlabel("b")
    plt.ylabel("Доля точек с изменением N")
    plt.title("Доля неустойчивых точек в зависимости от b")

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "changed_fraction_by_b.png",
        dpi=300
    )

    plt.close()


def run_full_sensitivity():
    run_full_sensitivity_tables()
    run_ten_kappa_points()
    run_zero_to_positive()
    run_small_model_research()


# ==================================================
# 3. РАЗРЕЖЕННАЯ МОДЕЛЬ
# ==================================================

def run_sparse_correctness():

    cases = [
        (2, 7, 1),
        (3, 11, 0),
        (5, 100, 7),
        (0, 1000, 0),
        (1, 1000, 1),
        (2, 10000, 1),
        (17, 10000, 23),
        (2, 100000, 1),
    ]

    rows = []

    print("\nПроверка разреженных алгоритмов:")

    for a, b, c in cases:

        values = (
            count_sp_naive(a, b, c),
            count_sp_fastpow(a, b, c),
            count_sp_iter(a, b, c),
        )

        equal = values[0] == values[1] == values[2]

        print(
            f"(a={a}, b={b}, c={c}): "
            f"{values[0]}, {values[1]}, {values[2]} "
            f"-> {'OK' if equal else 'ERROR'}"
        )

        rows.append({
            "a": a,
            "b": b,
            "c": c,
            "count_sp_naive": values[0],
            "count_sp_fastpow": values[1],
            "count_sp_iter": values[2],
            "equal": equal,
            "size_Y": len(Yk(b)),
        })

    write_csv("sparse_correctness.csv", rows)

    if not all(row["equal"] for row in rows):
        raise AssertionError(
            "Разреженные реализации расходятся"
        )


def run_sparse_timing():

    rows = []

    # Консервативная оценка скорости операций.
    # Если прогноз превышает 60 секунд,
    # алгоритм не запускается.

    max_operations_per_second = 1_000_000
    max_allowed_seconds = 60

    print("\nЗамеры разреженной модели (k=500):")

    for b in SPARSE_B_VALUES:

        a, c = 2, 1

        naive_ops, iter_ops = sparse_operation_estimates(b)

        naive_estimate = (
            naive_ops / max_operations_per_second
        )

        iter_estimate = (
            iter_ops / max_operations_per_second
        )

        row = {
            "b": b,
            "count_sp_naive_seconds": "",
            "count_sp_fastpow_seconds": "",
            "count_sp_iter_seconds": "",
            "naive_status": "",
            "iter_status": "",
        }

        print(f"b={b}")

        # Наивный алгоритм

        if naive_estimate <= max_allowed_seconds:

            t = _measure(count_sp_naive, a, b, c)

            row["count_sp_naive_seconds"] = t
            row["naive_status"] = "measured"

            print(f"  naive: {t:.6f} с")

        else:

            row["naive_status"] = "не выполнять (>60 с по оценке)"

            print("  naive: не выполнять (>60 с по оценке)")

        # Быстрое возведение в степень

        t = _measure(count_sp_fastpow, a, b, c)

        row["count_sp_fastpow_seconds"] = t

        print(f"  fastpow: {t:.6f} с")

        # Итеративный алгоритм

        if iter_estimate <= max_allowed_seconds:

            t = _measure(count_sp_iter, a, b, c)

            row["count_sp_iter_seconds"] = t
            row["iter_status"] = "measured"

            print(f"  iter: {t:.6f} с")

        else:

            row["iter_status"] = "не выполнять (>60 с по оценке)"

            print("  iter: не выполнять (>60 с по оценке)")

        rows.append(row)

    write_csv("sparse_timing.csv", rows)


def run_sparse_sensitivity():

    b_values = [
        10**6,
        10**9,
        10**12,
    ]

    rows = []

    print("\nЧувствительность разреженной модели, a=2, c=1:")

    for b in b_values:

        a, c = 2, 1

        n = cached_sparse_count(a, b, c)

        details = sensitivity_details(
            a, b, c, cached_sparse_count
        )

        kappa = max(
            (
                item["S_regularized"]
                for item in details
            ),
            default=0.0,
        )

        print(
            f"b={b}: N_sp={n}, "
            f"kappa_lab={kappa:.6g}"
        )

        for item in details:

            rows.append({
                "a": a,
                "b": b,
                "c": c,
                "N_sp": n,
                "perturbation": item["perturbation"],
                "a_new": item["a_new"],
                "b_new": item["b_new"],
                "c_new": item["c_new"],
                "N_sp_new": item["N_new"],
                "S_regularized": item["S_regularized"],
                "kappa_lab": kappa,
            })

    write_csv("sparse_sensitivity.csv", rows)


def run_sparse_c_one():

    b = 10**12

    a_values = [
        0,
        1,
        2,
        b - 1,
    ]

    rows = []

    print(
        "\nПроверка утверждения из п. 8.3.4 "
        "при b=10^12, c=1:"
    )

    for a in a_values:

        n = count_sp_fastpow(a, b, 1)

        rows.append({
            "a": a,
            "b": b,
            "c": 1,
            "N_sp": n,
        })

        print(f"a={a}: N_sp={n}")

    write_csv("sparse_c_equals_one.csv", rows)

    print(
        "При a=1 получаем N_sp=|Y(b)|=500. "
        "Следовательно, утверждение «для любого a "
        "N_sp=1» противоречит определению модели."
    )


def run_sparse_model():

    run_sparse_correctness()
    run_sparse_timing()
    run_sparse_sensitivity()
    run_sparse_c_one()


# ==================================================
# ГЛАВНОЕ МЕНЮ
# ==================================================

def main():

    print(
        "Выберите режим:\n"
        "1 — полный диапазон: проверка и время\n"
        "2 — чувствительность полной модели\n"
        "3 — разреженная модель: проверки, время "
        "и чувствительность\n"
        "4 — выполнить всё"
    )

    choice = input("Режим: ").strip()

    if choice == "1":

        run_full_correctness()
        run_full_timing()

    elif choice == "2":

        run_full_sensitivity()

    elif choice == "3":

        run_sparse_model()

    elif choice == "4":

        run_full_correctness()
        run_full_timing()
        run_full_sensitivity()
        run_sparse_model()

    else:

        print("Неизвестный режим.")


if __name__ == "__main__":
    main()
