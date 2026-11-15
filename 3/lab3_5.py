from math import atan


def f(x):
    return x**2 / (x**2 + 16)


def midpoints(x, h):
    return h * sum(f((left + right) / 2) for left, right in zip(x, x[1:]))


def trapezoids(x, h):
    return h * ((f(x[0]) + f(x[-1])) / 2 + sum(f(xi) for xi in x[1:-1]))


def simpson(x, h):
    odd = sum(f(xi) for xi in x[1:-1:2])
    even = sum(f(xi) for xi in x[2:-1:2])
    return h / 3 * (f(x[0]) + 4 * odd + 2 * even + f(x[-1]))


def main():
    a, b = 0, 2
    h1, h2 = 0.5, 0.25
    coarse = [a + i*h1 for i in range(round((b - a) / h1) + 1)]
    fine = [a + i*h2 for i in range(round((b - a) / h2) + 1)]
    print(f"Интеграл x^2/(x^2 + 16) на [0, 2], точное значение = {2 - 4*atan(0.5):.12f}")
    print("Метод                  h=0.5          h=0.25       Оценка для h=0.25    Уточнение")
    for name, method, order in (("Прямоугольники", midpoints, 2),
                                ("Трапеции", trapezoids, 2), ("Симпсон", simpson, 4)):
        first, second = method(coarse, h1), method(fine, h2)
        correction = (second - first) / ((h1 / h2)**order - 1)
        print(f"{name:16} {first:15.10f} {second:15.10f} {abs(correction):18.9e} {second + correction:15.10f}")
