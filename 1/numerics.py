import json
from math import isfinite
from pathlib import Path


def validate_vector(v, n):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError(f"Вектор должен содержать {n} чисел.")
    if any(type(x) not in (int, float) or not isfinite(x) for x in v):
        raise ValueError("Нужны конечные вещественные числа.")


def validate_matrix(a):
    if not isinstance(a, (list, tuple)) or not a:
        raise ValueError("Нужна непустая квадратная матрица.")
    n = len(a)
    for row in a:
        validate_vector(row, n)
    return n


def validate_eps(eps):
    if type(eps) not in (int, float) or not isfinite(eps) or eps <= 0:
        raise ValueError("Точность должна быть положительным конечным числом.")


def load_data(task, path=None):
    path = Path(path) if path is not None else Path(__file__).parent / "data" / f"lab1_{task}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Не удалось прочитать JSON-файл {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError("Входной файл должен содержать JSON-объект.")
    required = {1: ("a", "b"), 2: ("lower", "diagonal", "upper", "b"),
                3: ("a", "b", "eps"), 4: ("a", "eps"), 5: ("a", "eps")}
    for key in required[task]:
        if key not in data:
            raise ValueError(f"В файле отсутствует поле {key}.")
    if task == 2:
        diagonal = data["diagonal"]
        if not isinstance(diagonal, list) or not diagonal:
            raise ValueError("Главная диагональ должна быть непустым массивом.")
        n = len(diagonal)
        validate_vector(diagonal, n)
        validate_vector(data["lower"], n - 1)
        validate_vector(data["upper"], n - 1)
        validate_vector(data["b"], n)
    else:
        n = validate_matrix(data["a"])
        if task in (1, 3):
            validate_vector(data["b"], n)
    if task in (3, 4, 5):
        validate_eps(data["eps"])
    if "accuracies" in data:
        if not isinstance(data["accuracies"], list):
            raise ValueError("Поле accuracies должно быть массивом точностей.")
        for eps in data["accuracies"]:
            validate_eps(eps)
    return data


def identity(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]


def transpose(a):
    return [list(row) for row in zip(*a)]


def multiply(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def norm(v):
    return max((abs(x) for x in v), default=0.0)


def residual(a, x, b):
    return norm([sum(v * y for v, y in zip(row, x)) - rhs for row, rhs in zip(a, b)])


def matrix_error(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(len(a)) for j in range(len(a[i])))


def print_matrix(title, matrix):
    print(title)
    for row in matrix:
        print(" ".join(f"{value:16.10g}" for value in row))
