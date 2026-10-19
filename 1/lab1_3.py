from math import isfinite
from numerics import validate_matrix, validate_vector, validate_eps, norm, residual, load_data
from lab1_1 import solve_system


def iterate(a, b, eps=1e-6, seidel=False, max_iterations=100000):
    n = validate_matrix(a)
    validate_eps(eps)
    validate_vector(b, n)
    if any(a[i][i] == 0 for i in range(n)):
        raise ValueError("На диагонали есть нуль: переставьте уравнения.")
    alpha = [[-a[i][j] / a[i][i] if i != j else 0.0 for j in range(n)] for i in range(n)]
    beta = [b[i] / a[i][i] for i in range(n)]
    transition = [row[:] for row in alpha]
    if seidel:
        transition = [[0.0] * n for _ in range(n)]
        for j in range(n):
            for i in range(n):
                transition[i][j] = (alpha[i][j] if j > i else 0) + sum(
                    alpha[i][k] * transition[k][j] for k in range(i))
    contraction = max(sum(abs(v) for v in row) for row in transition)
    if contraction >= 1:
        raise ValueError("Условие сходимости в бесконечной норме не выполнено: ||T|| >= 1.")
    x = beta[:]
    history = []
    for step in range(1, max_iterations + 1):
        previous = x[:]
        for i in range(n):
            x[i] = beta[i] + sum(alpha[i][j] * (x[j] if seidel and j < i else previous[j])
                                 for j in range(n))
        error = contraction / (1 - contraction) * norm([x[i] - previous[i] for i in range(n)])
        if not all(isfinite(v) for v in x):
            raise ValueError("Итерации привели к переполнению.")
        history.append((step, error, residual(a, x, b)))
        if error <= eps:
            return x, history, contraction
    raise ValueError("Превышено максимальное число итераций.")


def main(data=None):
    data = load_data(3) if data is None else data
    a, b, eps = data["a"], data["b"], data["eps"]
    reference = solve_system(a, b)
    print(f"Заданная точность eps = {eps:g}")
    print("Эталонное решение через LU:", reference)
    print(f"Невязка эталона: {residual(a, reference, b):.3e}")
    counts = []
    for seidel, label in [(False, "Простые итерации"), (True, "Зейдель")]:
        x, history, q = iterate(a, b, eps, seidel)
        counts.append(len(history))
        print(label, "x =", x, "итераций:", len(history), "||T|| =", q)
        print("Оценка погрешности:", history[-1][1], "невязка:", history[-1][2])
        print("Отклонение от эталона:", norm([x[i] - reference[i] for i in range(len(x))]))
    if counts[0] == counts[1]:
        print("Сравнение: число итераций одинаково.")
    elif counts[0] > counts[1]:
        print(f"Сравнение: Зейдель требует на {counts[0] - counts[1]} итераций меньше.")
    else:
        print(f"Сравнение: простые итерации требуют на {counts[1] - counts[0]} итераций меньше.")
    print("Точность | Простые итерации | Зейдель")
    for accuracy in data.get("accuracies", [eps]):
        print(accuracy, *[len(iterate(a, b, accuracy, method)[1]) for method in (False, True)])
    return 0
