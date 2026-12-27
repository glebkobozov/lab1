"""Проверка наличия датасета для указанного варианта."""
import argparse
from pathlib import Path

EXPECTED = {
    "V2": "data/taxi_data.csv",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="V2", help="Номер варианта (например, V2)")
    args = parser.parse_args()
    target = Path(EXPECTED.get(args.variant.upper(), "data/taxi_data.csv"))
    if target.exists():
        print(f"OK: найден файл {target} ({target.stat().st_size:,} байт)")
    else:
        print(
            f"Файл {target} не найден.\n"
            "Скачайте taxi_data.csv из материалов ЛР № 6 в СДО и поместите в папку data/.\n"
            "Не коммитьте CSV-файл в Git (он уже добавлен в .gitignore)."
        )


if __name__ == "__main__":
    main()
