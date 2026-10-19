from math import isfinite
from numerics import norm, validate_eps
from systems import load_system


def functions(x, system):
    return tuple(expression(x) for expression in system["functions"])


def phi(x, system):
    return tuple(expression(x) for expression in system["phi"])


def jacobian(x, system):
    return [[expression(x) for expression in row] for row in system["jacobian"]]


def validate_start(x, system):
    if len(x) != len(system["functions"]) or not x or not all(isfinite(v) for v in x):
        raise ValueError("Начальное приближение должно содержать N конечных чисел.")
    bounds = system.get("bounds")
    if bounds is not None and any(not lower <= value <= upper
                                  for value, (lower, upper) in zip(x, bounds)):
        raise ValueError("Приближение вышло за границы заданной области.")


def solve_system(a, b):
    n = len(b)
    if not n or len(a) != n or any(len(row) != n for row in a):
        raise ValueError("Некорректная размерность линейной системы.")
    augmented = [list(a[i]) + [b[i]] for i in range(n)]
    if any(not isfinite(v) for row in augmented for v in row):
        raise ValueError("Линейная система содержит неконечные числа.")
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(augmented[i][k]))
        if augmented[pivot][k] == 0:
            raise ValueError("Матрица Якоби вырождена.")
        augmented[k], augmented[pivot] = augmented[pivot], augmented[k]
        for i in range(k + 1, n):
            multiplier = augmented[i][k] / augmented[k][k]
            for j in range(k + 1, n + 1):
                augmented[i][j] -= multiplier * augmented[k][j]
            augmented[i][k] = 0.0
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (augmented[i][n] - sum(augmented[i][j] * x[j]
                                     for j in range(i + 1, n))) / augmented[i][i]
    return x


def simple_iteration(eps=1e-6, x0=None, max_iterations=10000, system=None):
    validate_eps(eps)
    system = load_system() if system is None else system
    x = tuple(system["x0"] if x0 is None else x0)
    validate_start(x, system)
    n = len(x)
    q = system["q"]
    if not isfinite(q) or not 0 <= q < 1:
        raise ValueError("Для простых итераций требуется 0 <= q < 1.")
    history = []
    for step in range(1, max_iterations + 1):
        next_x = phi(x, system)
        validate_start(next_x, system)
        error = q / (1 - q) * norm([next_x[i] - x[i] for i in range(n)])
        residual = norm(functions(next_x, system))
        if not isfinite(residual):
            raise ValueError("Получена неконечная невязка.")
        history.append((step, next_x, error, residual))
        x = next_x
        if error <= eps:
            return x, history, q
    raise ValueError("Превышено максимальное число итераций.")


def newton(eps=1e-6, x0=None, max_iterations=10000, system=None):
    validate_eps(eps)
    system = load_system() if system is None else system
    x = tuple(system["x0"] if x0 is None else x0)
    validate_start(x, system)
    n = len(x)
    history = []
    for step in range(1, max_iterations + 1):
        j = jacobian(x, system)
        delta = solve_system(j, [-value for value in functions(x, system)])
        next_x = tuple(x[i] + delta[i] for i in range(n))
        if not all(isfinite(value) for value in next_x):
            raise ValueError("Получено неконечное приближение.")
        difference = norm([next_x[i] - x[i] for i in range(n)])
        residual = norm(functions(next_x, system))
        if not isfinite(residual):
            raise ValueError("Получена неконечная невязка.")
        history.append((step, next_x, difference, residual))
        x = next_x
        if difference <= eps:
            return x, history
    raise ValueError("Превышено максимальное число итераций.")


def print_history(history, error_label):
    n = len(history[0][1])
    print(" k " + " ".join(f"{'x' + str(i + 1):>17}" for i in range(n))
          + f" {error_label:>18} {'||F(x)||':>14}")
    for step, value, error, residual in history:
        print(f"{step:2d} " + " ".join(f"{coordinate:17.12f}" for coordinate in value)
              + f" {error:18.6e} {residual:14.6e}")
    print("x = (" + ", ".join(f"{value:.12f}" for value in history[-1][1])
          + f"), итераций: {len(history)}")


def main(eps=1e-6, system_path=None):
    system = load_system(system_path)
    print("Система F(x) = 0:")
    for expression in system["expressions"]:
        print(expression, "= 0")
    print("Начальное приближение:", system["x0"])
    x, history, q = simple_iteration(eps, system=system)
    print(f"\nПростые итерации: q = {q:.12g}")
    print_history(history, "оценка ошибки")
    x, history = newton(eps, system=system)
    print("\nМетод Ньютона")
    print_history(history, "||x(k)-x(k-1)||")
    print("\nТочность       Простые итерации    Ньютон")
    for accuracy in (1e-2, 1e-4, 1e-6, 1e-8):
        print(f"{accuracy:.0e} {len(simple_iteration(accuracy, system=system)[1]):20d} "
              f"{len(newton(accuracy, system=system)[1]):9d}")
