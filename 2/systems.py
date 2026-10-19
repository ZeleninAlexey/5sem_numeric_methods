import ast
import json
import math
from pathlib import Path


def expression_function(expression, n):
    names = {name: getattr(math, name) for name in
             ("sin", "cos", "tan", "exp", "log", "sqrt", "sinh", "cosh", "pi", "e")}
    names["abs"] = abs
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, TypeError) as error:
        raise ValueError("Некорректная формула.") from error
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name,
               ast.Load, ast.Constant, ast.Subscript, ast.Add, ast.Sub,
               ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("В формулах допустимы числа, x[i], арифметика и математические функции.")
        if isinstance(node, ast.Name) and node.id not in names and node.id != "x":
            raise ValueError(f"Неизвестное имя в формуле: {node.id}.")
        if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
            raise ValueError("В формулах допустимы только числовые константы.")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name)
                or node.func.id not in names or not callable(names[node.func.id])):
            raise ValueError("Недопустимый вызов в формуле.")
        if isinstance(node, ast.Subscript) and (not isinstance(node.value, ast.Name)
                or node.value.id != "x" or not isinstance(node.slice, ast.Constant)
                or type(node.slice.value) is not int or not 0 <= node.slice.value < n):
            raise ValueError("Индекс x[i] должен быть целым числом от 0 до N-1.")
    code = compile(tree, "<formula>", "eval")

    def evaluate(x):
        try:
            value = eval(code, {"__builtins__": {}, **names}, {"x": x})
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Формула должна возвращать конечное вещественное число.")
            return value
        except (ArithmeticError, TypeError, ValueError) as error:
            raise ValueError(f"Не удалось вычислить формулу: {expression}.") from error

    return evaluate


def load_system(path=None):
    path = Path(path) if path is not None else Path(__file__).with_name("system2.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Не удалось прочитать систему из {path}.") from error
    if not isinstance(data, dict):
        raise ValueError("Система должна быть задана JSON-объектом.")
    x0 = data.get("x0")
    if not isinstance(x0, list) or not x0 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in x0):
        raise ValueError("x0 должен содержать N конечных чисел.")
    n = len(x0)
    for key in ("functions", "phi"):
        if not isinstance(data.get(key), list) or len(data[key]) != n:
            raise ValueError(f"Поле {key} должно содержать N формул.")
    matrix = data.get("jacobian")
    if not isinstance(matrix, list) or len(matrix) != n or any(
            not isinstance(row, list) or len(row) != n for row in matrix):
        raise ValueError("Матрица Якоби должна содержать N строк по N формул.")
    q = data.get("q")
    if type(q) not in (int, float) or not math.isfinite(q) or not 0 <= q < 1:
        raise ValueError("Требуется коэффициент сжатия 0 <= q < 1.")
    bounds = data.get("bounds")
    if bounds is not None and (not isinstance(bounds, list) or len(bounds) != n or any(
            not isinstance(pair, list) or len(pair) != 2 or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in pair)
            or pair[0] > pair[1] for pair in bounds)):
        raise ValueError("bounds должен содержать N пар границ [min, max].")
    return {"x0": x0, "q": q, "bounds": bounds, "expressions": data["functions"],
            "functions": [expression_function(s, n) for s in data["functions"]],
            "phi": [expression_function(s, n) for s in data["phi"]],
            "jacobian": [[expression_function(s, n) for s in row] for row in matrix]}
