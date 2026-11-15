from math import fsum
from pathlib import Path

from linear_systems import solve_system


def least_squares(x, y, degree):
    n = degree + 1
    matrix = [[sum(xi**(i + j) for xi in x) for j in range(n)] for i in range(n)]
    rhs = [fsum(yi * xi**i for xi, yi in zip(x, y)) for i in range(n)]
    return solve_system(matrix, rhs)


def polynomial(coefficients, x):
    return sum(a * x**i for i, a in enumerate(coefficients))


def save_plot(x, y, fits):
    import matplotlib.pyplot as plt

    grid = [x[0] + (x[-1] - x[0]) * i / 200 for i in range(201)]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(x, y, "o:", color="black", label="Табличная функция")
    for degree, style in ((1, "-"), (2, "--")):
        ax.plot(grid, [polynomial(fits[degree], xi) for xi in grid], style,
                linewidth=4 if degree == 1 else 2, label=f"МНК, степень {degree}")
    ax.set(xlabel="x", ylabel="y", title="Приближение табличной функции методом наименьших квадратов")
    ax.grid(alpha=0.25)
    ax.legend()
    path = Path(__file__).with_name("lab3_3.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"График сохранён в {path}")


def main(plot=False):
    x = [-5, -3, -1, 1, 3, 5]
    y = [-1.3734, -1.249, -0.7854, 0.7854, 1.249, 1.3734]
    fits = {}
    for degree in (1, 2):
        coefficients = least_squares(x, y, degree)
        fits[degree] = coefficients
        error = sum((polynomial(coefficients, xi) - yi)**2 for xi, yi in zip(x, y))
        print(f"Степень {degree}, коэффициенты от a0 до a{degree}:",
              *(f"{a:.10f}" for a in coefficients))
        print(f"Сумма квадратов ошибок = {error:.10f}")
    if plot:
        save_plot(x, y, fits)
