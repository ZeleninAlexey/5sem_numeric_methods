from math import atan, prod


def lagrange(nodes, values, x):
    result = 0.0
    for i, xi in enumerate(nodes):
        basis = 1.0
        for j, xj in enumerate(nodes):
            if j != i:
                basis *= (x - xj) / (xi - xj)
        result += values[i] * basis
    return result


def divided_differences(nodes, values):
    row = values[:]
    coefficients = [row[0]]
    for order in range(1, len(nodes)):
        row = [(row[i + 1] - row[i]) / (nodes[i + order] - nodes[i])
               for i in range(len(row) - 1)]
        coefficients.append(row[0])
    return coefficients


def newton(nodes, coefficients, x):
    result = coefficients[0]
    factor = 1.0
    for i in range(1, len(nodes)):
        factor *= x - nodes[i - 1]
        result += coefficients[i] * factor
    return result


def main():
    point = -0.5
    for label, nodes in (("а", [-3, -1, 1, 3]), ("б", [-3, 0, 1, 3])):
        values = [atan(x) for x in nodes]
        print(f"\n{label}) Узлы: {nodes}, x* = {point}")
        print("Лагранж: L(x) = сумма A_i * произведение (x - x_j) по j != i")
        weights = [yi / prod(xi - xj for j, xj in enumerate(nodes) if j != i)
                   for i, (xi, yi) in enumerate(zip(nodes, values))]
        print("A_i:", *(f"{value:.9f}" for value in weights))
        coefficients = divided_differences(nodes, values)
        print("Ньютон: N(x) = сумма B_i * произведение (x - x_j) по j < i")
        print("B_i:", *(f"{value:.9f}" for value in coefficients))
        exact = atan(point)
        print(f"arctg(x*) = {exact:.10f}")
        for name, result in (("L", lagrange(nodes, values, point)),
                             ("N", newton(nodes, coefficients, point))):
            print(f"{name}(x*) = {result:.10f}, абсолютная погрешность = {abs(exact - result):.10f}")
