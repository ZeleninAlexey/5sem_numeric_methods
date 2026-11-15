from linear_systems import sweep


def natural_spline(x, y):
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    lower, diagonal, upper, rhs = [0.0] * n, [1.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n - 1):
        lower[i] = h[i - 1]
        diagonal[i] = 2 * (h[i - 1] + h[i])
        upper[i] = h[i]
        rhs[i] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    c, _, _ = sweep(lower, diagonal, upper, rhs)
    pieces = []
    for i, step in enumerate(h):
        b = (y[i + 1] - y[i]) / step - step * (2 * c[i] + c[i + 1]) / 3
        d = (c[i + 1] - c[i]) / (3 * step)
        pieces.append((y[i], b, c[i], d))
    return pieces


def main():
    x = [-3, -1, 1, 3, 5]
    y = [-1.2490, -0.78540, 0.78540, 1.2490, 1.3734]
    point = -0.5
    print("S(x) = a + b*t + c*t^2 + d*t^3, t = x - x_i")
    print("Интервал             a            b            c            d")
    for i, (a, b, c, d) in enumerate(natural_spline(x, y)):
        print(f"[{x[i]:2}, {x[i+1]:2}]   {a:12.8f} {b:12.8f} {c:12.8f} {d:12.8f}")
        if x[i] <= point <= x[i + 1]:
            t = point - x[i]
            result = a + b*t + c*t**2 + d*t**3
    print(f"S({point}) = {result:.10f}")
