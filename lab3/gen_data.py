#!/usr/bin/env python3
"""
Генератор тестовых данных для ЛР №3.

Создаёт в папке data/<M>x<N>/ три файла:
    in.dat     - "M N"
    AData.dat  - матрица A (M x N)
    bData.dat  - вектор b (M)

Примеры:
    python gen_data.py 1000 500
    python gen_data.py 1000 500 --binary
"""
import argparse
import time
from pathlib import Path

import numpy as np


def write_array(path: Path, data: np.ndarray, binary: bool) -> None:
    if binary:
        data.tofile(path)
    else:
        np.savetxt(path, data, fmt="%.8f")


def main() -> None:
    parser = argparse.ArgumentParser(description="Генератор тестовых данных для ЛР №3")
    parser.add_argument("M", type=int, help="число строк матрицы (длина вектора b)")
    parser.add_argument("N", type=int, help="число столбцов матрицы (размерность решения x)")
    parser.add_argument("--out", type=Path, default=None,
                        help="папка вывода (по умолчанию data/<M>x<N>)")
    parser.add_argument("--seed", type=int, default=42, help="seed генератора")
    parser.add_argument("--binary", action="store_true",
                        help="писать в бинарном формате float64 вместо текстового")
    args = parser.parse_args()

    if args.M <= 0 or args.N <= 0:
        parser.error("M и N должны быть положительными")

    M, N = args.M, args.N
    out_dir = args.out or Path(__file__).resolve().parent / "data" / f"{M}x{N}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    # Матрица с хорошей обусловленностью: случайная + диагональное преобладание
    A = rng.uniform(-1.0, 1.0, size=(M, N))
    # Добавим диагональное преобладание для устойчивости метода сопряжённых градиентов
    for i in range(min(M, N)):
        A[i, i] += N
    b = rng.uniform(-1.0, 1.0, size=M)

    (out_dir / "in.dat").write_text(f"{M} {N}\n", encoding="utf-8")
    write_array(out_dir / "AData.dat", A, args.binary)
    write_array(out_dir / "bData.dat", b, args.binary)
    fmt = "binary float64" if args.binary else "text"

    dt = time.perf_counter() - t0
    print(f"Готово: {M}x{N}, формат: {fmt}, папка: {out_dir}, время: {dt:.1f} с")
    for name in ("in.dat", "AData.dat", "bData.dat"):
        size_mb = (out_dir / name).stat().st_size / 1024 / 1024
        print(f"  {name:10s} {size_mb:8.2f} МБ")


if __name__ == "__main__":
    main()
