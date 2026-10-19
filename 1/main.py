import argparse
import importlib
from numerics import load_data


def main():
    parser = argparse.ArgumentParser(description="Лабораторная 1: чтение данных из JSON")
    parser.add_argument("--task", choices=["1", "2", "3", "4", "5", "all"], default="1")
    parser.add_argument("--input", help="путь к JSON-файлу выбранного задания")
    parser.add_argument("--example", action="store_true", help="использовать файлы примеров из data")
    args = parser.parse_args()
    if args.input and (args.task == "all" or args.example):
        parser.error("--input используется для одного задания без --example")
    try:
        tasks = range(1, 6) if args.task == "all" else [int(args.task)]
        for task in tasks:
            data = load_data(task, args.input)
            print(f"\nПодлабораторная 1.{task}")
            module = importlib.import_module(f"lab1_{task}")
            status = module.main(data)
            if status:
                return status
    except (ValueError, OverflowError) as error:
        print(f"Ошибка: {error}")
        return 1
    except KeyboardInterrupt:
        print("\nВыполнение прервано.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
