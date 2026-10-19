from numerics import (
    validate_matrix, validate_vector, identity, multiply, residual,
    matrix_error, print_matrix, load_data,
)


def lu_decomposition(a):
    n = validate_matrix(a)
    l = identity(n)
    u = [[float(v) for v in row] for row in a]
    p = identity(n)
    swaps = 0
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(u[i][k]))
        if u[pivot][k] == 0:
            raise ValueError("Матрица вырождена: единственного решения и обратной матрицы нет.")
        if pivot != k:
            u[k], u[pivot] = u[pivot], u[k]
            p[k], p[pivot] = p[pivot], p[k]
            for j in range(k):
                l[k][j], l[pivot][j] = l[pivot][j], l[k][j]
            swaps += 1
        for i in range(k + 1, n):
            l[i][k] = u[i][k] / u[k][k]
            for j in range(k + 1, n):
                u[i][j] -= l[i][k] * u[k][j]
            u[i][k] = 0.0
    return l, u, p, swaps


def solve_lu(l, u, p, b):
    n = len(l)
    validate_vector(b, n)
    pb = [sum(p[i][j] * b[j] for j in range(n)) for i in range(n)]
    y = [0.0] * n
    for i in range(n):
        y[i] = (pb[i] - sum(l[i][j] * y[j] for j in range(i))) / l[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(u[i][j] * x[j] for j in range(i + 1, n))) / u[i][i]
    return x


def solve_system(a, b):
    l, u, p, _ = lu_decomposition(a)
    return solve_lu(l, u, p, b)


def inverse_from_lu(l, u, p):
    n = len(l)
    inverse = [[0.0] * n for _ in range(n)]
    for j in range(n):
        e = [float(i == j) for i in range(n)]
        column = solve_lu(l, u, p, e)
        for i in range(n):
            inverse[i][j] = column[i]
    return inverse


def inverse_matrix(a):
    l, u, p, _ = lu_decomposition(a)
    return inverse_from_lu(l, u, p)


def determinant(u, swaps):
    result = (-1.0) ** swaps
    for i in range(len(u)):
        result *= u[i][i]
    return result


def main(data=None):
    data = load_data(1) if data is None else data
    a, b = data["a"], data["b"]
    l, u, p, swaps = lu_decomposition(a)
    lu = multiply(l, u)
    pa = multiply(p, a)
    x = solve_lu(l, u, p, b)
    inverse = inverse_from_lu(l, u, p)
    product = multiply(a, inverse)
    print_matrix("A:", a)
    print("b =", b)
    print_matrix("L:", l)
    print_matrix("U:", u)
    print_matrix("P:", p)
    print_matrix("L * U:", lu)
    print_matrix("P * A:", pa)
    print(f"Проверка L * U = P * A, max|LU - PA|: {matrix_error(lu, pa):.3e}")
    print("Решение Ax = b:", x)
    print(f"Невязка max|Ax - b|: {residual(a, x, b):.3e}")
    print_matrix("Обратная матрица A^(-1), найденная через LU:", inverse)
    print(f"Определитель через LU: {determinant(u, swaps):.12g}")
    print(f"Число перестановок строк: {swaps}")
    print_matrix("A * A^(-1):", product)
    print_matrix("E:", identity(len(a)))
    print(f"Проверка A * A^(-1) = E, max|AA^(-1) - E|: {matrix_error(product, identity(len(a))):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
