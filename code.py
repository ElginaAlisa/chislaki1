
import time
from functools import lru_cache


K = 500


def _check_parameters(a: int, b: int, c: int) -> None:
    if type(a) is not int or type(b) is not int or type(c) is not int:
        raise TypeError("a, b и c должны быть целыми числами")

    if b < 2:
        raise ValueError("b должно быть не меньше 2")

    if not 0 <= a < b or not 0 <= c < b:
        raise ValueError("a и c должны принадлежать диапазону от 0 до b - 1")


# Полная модель

def count_naive(a: int, b: int, c: int) -> int:
    _check_parameters(a, b, c)
    count = 0

    for y in range(b):
        power = 1

        for _ in range(y):
            power = (power * a) % b

        if power == c:
            count += 1

    return count


def count_fastpow(a: int, b: int, c: int) -> int:
    _check_parameters(a, b, c)
    count = 0

    for y in range(b):
        if pow(a, y, b) == c:
            count += 1

    return count


def count_iter(a: int, b: int, c: int) -> int:
    _check_parameters(a, b, c)
    count = 0
    power = 1

    for _ in range(b):
        if power == c:
            count += 1

        power = (power * a) % b

    return count


# Разреженная модель

def Yk(b: int, k: int = K) -> list[int]:
    if type(b) is not int or b < 2:
        raise ValueError("b должно быть целым числом не меньше 2")

    if type(k) is not int or k < 2:
        raise ValueError("k должно быть целым числом не меньше 2")

    return sorted({
        (i * (b - 1)) // (k - 1)
        for i in range(k)
    })


def count_sp_naive(a: int, b: int, c: int) -> int:
    _check_parameters(a, b, c)
    count = 0

    for y in Yk(b):
        power = 1

        for _ in range(y):
            power = (power * a) % b

        if power == c:
            count += 1

    return count


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    _check_parameters(a, b, c)
    count = 0

    for y in Yk(b):
        if pow(a, y, b) == c:
            count += 1

    return count


def count_sp_iter(a: int, b: int, c: int) -> int:
    _check_parameters(a, b, c)

    selected_y = set(Yk(b))
    count = 0
    power = 1

    for y in range(b):
        if y in selected_y and power == c:
            count += 1

        power = (power * a) % b

    return count


# Измерение времени

def measure_time(func, a: int, b: int, c: int) -> float:
    start = time.perf_counter()
    func(a, b, c)
    return time.perf_counter() - start


# Возмущения параметров

def get_perturbations(a: int, b: int, c: int):
    result = [
        ("a+1", (a + 1) % b, b, c),
        ("a-1", (a - 1) % b, b, c),
        ("c+1", a, b, (c + 1) % b),
        ("c-1", a, b, (c - 1) % b),
    ]

    for name, new_b in (("b+1", b + 1), ("b-1", b - 1)):
        if new_b >= 2:
            result.append((
                name,
                a % new_b,
                new_b,
                c % new_b
            ))

    return result


# Чувствительность к одному возмущению

def sensitivity_for_perturbation(
    a: int,
    b: int,
    c: int,
    new_a: int,
    new_b: int,
    new_c: int,
    count_function=count_iter,
) -> float:

    old_n = count_function(a, b, c)
    new_n = count_function(new_a, new_b, new_c)

    delta = max(
        abs(new_a - a) / max(abs(a), 1),
        abs(new_b - b) / max(abs(b), 1),
        abs(new_c - c) / max(abs(c), 1),
    )

    if delta == 0:
        return 0.0

    relative_output_change = abs(new_n - old_n) / max(old_n, 1)

    return relative_output_change / delta


# Подробная информация о шести возмущениях

def sensitivity_details(a: int, b: int, c: int, count_function=count_iter):
    old_n = count_function(a, b, c)
    details = []

    for name, new_a, new_b, new_c in get_perturbations(a, b, c):
        new_n = count_function(new_a, new_b, new_c)

        delta = max(
            abs(new_a - a) / max(abs(a), 1),
            abs(new_b - b) / max(abs(b), 1),
            abs(new_c - c) / max(abs(c), 1),
        )

        if delta == 0:
            continue

        regularized = (
            abs(new_n - old_n) / max(old_n, 1)
        ) / delta

        if old_n == 0 and new_n > 0:
            strict = float("inf")
        elif old_n == 0 and new_n == 0:
            strict = None
        else:
            strict = (
                abs(new_n - old_n) / abs(old_n)
            ) / delta

        details.append({
            "perturbation": name,
            "a_new": new_a,
            "b_new": new_b,
            "c_new": new_c,
            "N_old": old_n,
            "N_new": new_n,
            "S_regularized": regularized,
            "S_strict": strict,
        })

    return details


# Число обусловленности

def kappa_lab(a: int, b: int, c: int, count_function=count_iter) -> float:
    details = sensitivity_details(a, b, c, count_function)

    if not details:
        return 0.0

    return max(item["S_regularized"] for item in details)


# Кэширование результатов для больших исследований

@lru_cache(maxsize=None)
def cached_count(a: int, b: int, c: int) -> int:
    return count_iter(a, b, c)


@lru_cache(maxsize=None)
def cached_sparse_count(a: int, b: int, c: int) -> int:
    return count_sp_fastpow(a, b, c)


# Оценка числа умножений в разреженной модели

def sparse_operation_estimates(b: int, k: int = K):
    y_values = Yk(b, k)

    naive_operations = sum(y_values)
    iter_operations = b

    return naive_operations, iter_operations
