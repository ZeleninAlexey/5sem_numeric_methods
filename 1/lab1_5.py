import cmath
from math import sqrt
from numerics import validate_matrix, validate_eps, identity, multiply, print_matrix, matrix_error, load_data


def reflector(x):
    length = sqrt(sum(abs(v)**2 for v in x))
    if length == 0:
        return None
    phase = x[0] / abs(x[0]) if x[0] != 0 else 1
    v = list(x)
    v[0] += phase * length
    scale = sqrt(sum(abs(z)**2 for z in v))
    return [z / scale for z in v]


def qr_decomposition(a):
    n = validate_matrix(a)
    r = [[float(v) for v in row] for row in a]
    q = identity(n)
    for k in range(n):
        v = reflector([r[i][k] for i in range(k, n)])
        if v is None:
            continue
        for j in range(k, n):
            dot = sum(v[t] * r[k+t][j] for t in range(len(v)))
            for t in range(len(v)):
                r[k+t][j] -= 2 * v[t] * dot
        for i in range(n):
            dot = sum(q[i][k+t] * v[t] for t in range(len(v)))
            for t in range(len(v)):
                q[i][k+t] -= 2 * dot * v[t]
        for i in range(k+1, n):
            r[i][k] = 0.0
    return q, r


def hessenberg(a):
    h = [[float(v) for v in row] for row in a]
    n = len(h)
    for k in range(n-2):
        v = reflector([h[i][k] for i in range(k+1, n)])
        if v is None:
            continue
        for j in range(n):
            dot = sum(v[t] * h[k+1+t][j] for t in range(len(v)))
            for t in range(len(v)):
                h[k+1+t][j] -= 2 * v[t] * dot
        for i in range(n):
            dot = sum(h[i][k+1+t] * v[t] for t in range(len(v)))
            for t in range(len(v)):
                h[i][k+1+t] -= 2 * dot * v[t]
        for i in range(k+2, n):
            h[i][k] = 0.0
    return h


def qr_eigenvalues(a, eps=1e-6, max_iterations=10000):
    validate_matrix(a)
    validate_eps(eps)
    h = hessenberg(a)
    values, history = [], []
    while len(h) > 1:
        n = len(h)
        coupling = abs(h[-1][-2])
        if coupling <= eps * max(1.0, abs(h[-1][-1]) + abs(h[-2][-2])):
            values.append(h[-1][-1])
            h = [row[:-1] for row in h[:-1]]
            continue
        aa, bb, cc, dd = h[-2][-2], h[-2][-1], h[-1][-2], h[-1][-1]
        discriminant = (aa - dd)**2 + 4 * bb * cc
        if n == 2 or abs(h[-2][-3]) <= eps * max(1.0, abs(h[-3][-3]) + abs(aa)):
            delta = cmath.sqrt(discriminant)
            values.extend([(aa + dd + delta) / 2, (aa + dd - delta) / 2])
            h = [row[:-2] for row in h[:-2]]
            continue
        if len(history) >= max_iterations:
            raise ValueError("QR-алгоритм не сошёлся за заданное число итераций.")
        q, r = qr_decomposition(h)
        h = multiply(r, q)
        for i in range(n):
            for j in range(i-1):
                h[i][j] = 0.0
        history.append((n, abs(h[-1][-2])))
    if h:
        values.append(h[0][0])
    return values, history


def main(data=None):
    data = load_data(5) if data is None else data
    a, eps = data["a"], data["eps"]
    print(f"Заданная точность eps = {eps:g}")
    print_matrix("Исходная матрица A:", a)
    q, r = qr_decomposition(a)
    print_matrix("Q:", q)
    print_matrix("R:", r)
    qr = multiply(q, r)
    print_matrix("Q * R:", qr)
    print(f"Проверка Q * R = A, max|QR - A|: {matrix_error(qr, a):.3e}")
    values, history = qr_eigenvalues(a, eps)
    print("Собственные значения:")
    for value in values:
        print(value)
    print("Число QR-итераций:", len(history))
    return 0
