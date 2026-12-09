
from code import (
    count_naive,
    count_fastpow,
    count_iter,
    count_sp_naive,
    count_sp_fastpow,
    count_sp_iter,
    measure_time,
)


def input1(mode, index):
    """Проверочные точки и точки для эксперимента с полным диапазоном."""

    if mode == 1:
        tests = [
            (2, 7, 4),
            (2, 7, 3),
            (3, 11, 1),
            (0, 7, 0),
            (0, 7, 1),
        ]

        return tests[index - 1]

    if mode == 2:
        tests = [
            (2, 100, 1),
            (2, 300, 1),
            (2, 1000, 1),
            (2, 3000, 1),
            (2, 10000, 1),
        ]

        return tests[index - 1]

    raise ValueError("Неизвестный режим input1")


# Проверка полного диапазона

def task4_1(a, b, c):
    result = count_naive(a, b, c)
    print(result)
    return result


def task4_2(a, b, c):
    result = count_fastpow(a, b, c)
    print(result)
    return result


def task4_3(a, b, c):
    result = count_iter(a, b, c)
    print(result)
    return result


# Замеры времени полного диапазона

def task6_21(a, b, c):
    result = measure_time(count_naive, a, b, c)
    print(f"{result:.6f} sec.")
    return result


def task6_22(a, b, c):
    result = measure_time(count_fastpow, a, b, c)
    print(f"{result:.6f} sec.")
    return result


def task6_23(a, b, c):
    result = measure_time(count_iter, a, b, c)
    print(f"{result:.6f} sec.")
    return result


# Замеры времени разреженного диапазона

def task_sparse_time(func, a, b, c):
    result = measure_time(func, a, b, c)
    print(f"{result:.6f} sec.")
    return result


B_VALUES = [100, 300, 1000, 3000, 10000]

SPARSE_B_VALUES = [
    10**3,
    10**5,
    10**7,
    10**9,
    10**12,
    10**15,
]
