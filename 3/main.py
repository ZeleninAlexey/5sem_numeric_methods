import argparse

import lab3_1
import lab3_2
import lab3_3
import lab3_4
import lab3_5


def main():
    tasks = {"1": lab3_1, "2": lab3_2, "3": lab3_3, "4": lab3_4, "5": lab3_5}
    parser = argparse.ArgumentParser(description="Лабораторная работа 3, вариант 10")
    parser.add_argument("--task", choices=[*tasks, "all"], default="1")
    parser.add_argument("--plot", action="store_true", help="сохранить график для задания 3.3")
    args = parser.parse_args()
    for number in tasks if args.task == "all" else [args.task]:
        print(f"\nЗадание 3.{number}, вариант 10")
        if number == "3":
            lab3_3.main(plot=args.plot)
        else:
            tasks[number].main()


if __name__ == "__main__":
    main()
