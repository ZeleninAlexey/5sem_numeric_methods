from numerics import validate_vector, load_data


def sweep(a, b, c, d):
    n = len(b)
    if not n:
        raise ValueError("Главная диагональ должна быть непустой.")
    for v in (a, b, c, d):
        validate_vector(v, n)
    if a[0] != 0 or c[-1] != 0:
        raise ValueError("Требуется a[0] = c[-1] = 0.")
    p, q = [0.0] * n, [0.0] * n
    for i in range(n):
        denominator = b[i] + (a[i] * p[i - 1] if i else 0)
        if denominator == 0:
            raise ValueError(f"Прогонка неприменима: нулевой знаменатель на шаге {i + 1}.")
        p[i] = -c[i] / denominator
        q[i] = (d[i] - (a[i] * q[i - 1] if i else 0)) / denominator
    x = q[:]
    for i in range(n - 2, -1, -1):
        x[i] = p[i] * x[i + 1] + q[i]
    return x, p, q


def sweep_residual(a, b, c, x, d):
    error = 0.0
    for i in range(len(b)):
        value = b[i] * x[i] - d[i]
        if i > 0:
            value += a[i] * x[i - 1]
        if i + 1 < len(b):
            value += c[i] * x[i + 1]
        error = max(error, abs(value))
    return error


def main(data=None):
    data = load_data(2) if data is None else data
    a = [0.0] + data["lower"]
    b = data["diagonal"]
    c = data["upper"] + [0.0]
    d = data["b"]
    x, p, q = sweep(a, b, c, d)
    print("Поддиагональ:", data["lower"])
    print("Главная диагональ:", b)
    print("Наддиагональ:", data["upper"])
    print("Правая часть:", d)
    print(" i                P_i                Q_i")
    for i in range(len(b)):
        print(f"{i + 1:2d} {p[i]:18.12g} {q[i]:18.12g}")
    print("Решение системы:", x)
    print(f"Невязка по трём диагоналям: {sweep_residual(a, b, c, x, d):.3e}")
    return 0
