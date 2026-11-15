def derivatives(x, y, point):
    i = x.index(point)
    h = x[i + 1] - x[i]
    left = (y[i] - y[i - 1]) / h
    right = (y[i + 1] - y[i]) / h
    return (left + right) / 2, (right - left) / h


def main():
    x = [0, 0.5, 1.0, 1.5, 2.0]
    y = [0, 0.97943, 1.8415, 2.4975, 2.9093]
    point = 1.0
    first, second = derivatives(x, y, point)
    print(f"Центральные разности при h = 0.5 и x* = {point}")
    print(f"y'({point}) = {first:.6f}")
    print(f"y''({point}) = {second:.6f}")
