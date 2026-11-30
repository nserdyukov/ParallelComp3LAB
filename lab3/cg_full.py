#!/usr/bin/env python3
"""
Лабораторная работа №3. Часть 1: параллельный метод сопряжённых градиентов (полная версия).
Решает СЛАУ Ax = b (переопределённая система, M > N) через нормальные уравнения A^T A x = A^T b.

Векторы x, r, p распределены по процессам (части длины N).
Для операций с матрицей используется Allgatherv (сбор полного x/p),
для скалярных произведений — Allreduce (MPI.SUM).

Запуск (из папки lab3):
    mpiexec -n 4 python cg_full.py 1000x500
    mpiexec -n 2 python cg_full.py 1000x500 --tol 1e-8 --max-iter 1000 --alpha 0.0
"""
import common  # ставит OMP_NUM_THREADS=1 ДО импорта numpy

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI


def resolve_dir(arg: str) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    p = Path(__file__).resolve().parent / "data" / arg
    if p.is_dir():
        return p
    sys.exit(f"Папка с данными не найдена: {arg}")


def atb_local(A_part: np.ndarray, b_part: np.ndarray) -> np.ndarray:
    """Локальный вклад в A^T b: A_part.T @ b_part (вектор длины N)."""
    return A_part.T @ b_part


def ata_times_vec(comm, A_part: np.ndarray, v_full: np.ndarray) -> np.ndarray:
    """Вычисляет A^T A v (полный вектор длины N) с помощью Allreduce."""
    N = A_part.shape[1]
    z_part = A_part @ v_full                 # длина local_M
    AtA_part = A_part.T @ z_part             # длина N
    AtA_full = np.empty(N, dtype=np.float64)
    comm.Allreduce([AtA_part, MPI.DOUBLE], [AtA_full, MPI.DOUBLE], op=MPI.SUM)
    return AtA_full


def run(comm, data_dir: Path, max_iter: int, tol: float, alpha_reg: float) -> None:
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ---- 1. Размеры: читает процесс 0, Bcast рассылает ----
    dims = np.empty(2, dtype=np.int64)
    if rank == 0:
        dims[:] = common.read_header(data_dir)
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    # ---- 2. Разбиение строк M и элементов N по процессам ----
    rcounts_M, displs_M = common.split_rows(M, size)
    rcounts_N, displs_N = common.split_rows(N, size)
    local_M = rcounts_M[rank]
    local_N = rcounts_N[rank]
    rcounts_N_arr = np.array(rcounts_N, dtype=np.int32)
    displs_N_arr = np.array(displs_N, dtype=np.int32)

    # ---- 3. Процесс 0 читает A и b, Scatterv распределяет ----
    A_full = b_full = None
    if rank == 0:
        t0 = time.perf_counter()
        A_full, b_full = common.read_data(data_dir, M, N)
        t_read = time.perf_counter() - t0
        print(f"Набор: {data_dir.name}, M = {M}, N = {N}, процессов: {size}, чтение: {t_read:.3f} с")
        print(f"  rcounts_M = {rcounts_M}")
        print(f"  rcounts_N = {rcounts_N}")
    else:
        A_full = np.empty((M, N), dtype=np.float64)
        b_full = np.empty(M, dtype=np.float64)

    A_part = np.empty((local_M, N), dtype=np.float64)
    b_part = np.empty(local_M, dtype=np.float64)

    sendA = [A_full, [r * N for r in rcounts_M], [d * N for d in displs_M], MPI.DOUBLE] if rank == 0 else None
    comm.Scatterv(sendA, A_part, root=0)

    sendB = [b_full, rcounts_M, displs_M, MPI.DOUBLE] if rank == 0 else None
    comm.Scatterv(sendB, b_part, root=0)

    # ---- 4. Инициализация x = 0 (распределённо) ----
    x_part = np.zeros(local_N, dtype=np.float64)

    # ---- 5. Вычисляем A^T b (полный вектор длины N на всех процессах) ----
    Atb_part = atb_local(A_part, b_part)
    Atb_full = np.empty(N, dtype=np.float64)
    comm.Allreduce([Atb_part, MPI.DOUBLE], [Atb_full, MPI.DOUBLE], op=MPI.SUM)

    # ---- 6. Начальная невязка r = A^T b - A^T A x, x = 0 => r = A^T b ----
    r_part = Atb_full[displs_N[rank]:displs_N[rank] + local_N].copy()
    p_part = r_part.copy()

    r_norm_sq_part = float(np.dot(r_part, r_part))
    r_norm_sq = np.empty(1, dtype=np.float64)
    comm.Allreduce([np.array([r_norm_sq_part], dtype=np.float64), MPI.DOUBLE],
                   [r_norm_sq, MPI.DOUBLE], op=MPI.SUM)
    r_norm_sq = float(r_norm_sq[0])

    converged = False
    iters = 0

    # ---- 7. Основной цикл CG (вычислительное ядро) ----
    t_kernel_start = MPI.Wtime()

    if r_norm_sq > tol * tol:
        for it in range(max_iter):
            iters = it + 1

            # Собираем полный p на всех процессах
            p_full = np.empty(N, dtype=np.float64)
            comm.Allgatherv([p_part, local_N, MPI.DOUBLE],
                            [p_full, rcounts_N_arr, displs_N_arr, MPI.DOUBLE])

            # q = A^T A p (+ alpha_reg * p для регуляризации по Тихонову)
            q_full = ata_times_vec(comm, A_part, p_full)
            if alpha_reg > 0.0:
                q_full += alpha_reg * p_full

            # Скалярные произведения: (r, r) и (p, q)
            pq_part = float(np.dot(p_part, p_full[displs_N[rank]:displs_N[rank] + local_N]))
            pq = np.empty(1, dtype=np.float64)
            comm.Allreduce([np.array([pq_part], dtype=np.float64), MPI.DOUBLE],
                           [pq, MPI.DOUBLE], op=MPI.SUM)
            pq = float(pq[0])

            alpha = r_norm_sq / pq

            # x = x + alpha * p
            x_part += alpha * p_part

            # r = r - alpha * q
            q_part = q_full[displs_N[rank]:displs_N[rank] + local_N]
            r_part -= alpha * q_part

            r_norm_sq_new_part = float(np.dot(r_part, r_part))
            r_norm_sq_new = np.empty(1, dtype=np.float64)
            comm.Allreduce([np.array([r_norm_sq_new_part], dtype=np.float64), MPI.DOUBLE],
                           [r_norm_sq_new, MPI.DOUBLE], op=MPI.SUM)
            r_norm_sq_new = float(r_norm_sq_new[0])

            if np.sqrt(r_norm_sq_new) < tol:
                r_norm_sq = r_norm_sq_new
                converged = True
                break

            beta = r_norm_sq_new / r_norm_sq
            p_part = r_part + beta * p_part
            r_norm_sq = r_norm_sq_new

    t_kernel_end = MPI.Wtime()
    t_kernel = t_kernel_end - t_kernel_start

    # ---- 8. Сбор окончательного x на процессе 0 (Gatherv) ----
    x_full = None
    if rank == 0:
        x_full = np.empty(N, dtype=np.float64)
    recvX = [x_full, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None
    comm.Gatherv([x_part, MPI.DOUBLE], recvX, root=0)

    # ---- 9. Вывод, проверка, запись (только процесс 0) ----
    if rank != 0:
        return

    print(f"Итераций: {iters}, сходимость: {'да' if converged else 'нет'}, "
          f"||r|| = {np.sqrt(r_norm_sq):.3e}, время ядра: {t_kernel:.6f} с")

    # Верификация через numpy.linalg.lstsq
    t0 = time.perf_counter()
    x_numpy = np.linalg.lstsq(A_full, b_full, rcond=None)[0]
    t_lstsq = time.perf_counter() - t0

    max_diff = float(np.max(np.abs(x_full - x_numpy))) if N > 0 else 0.0
    ok = np.allclose(x_full, x_numpy, rtol=1e-6, atol=1e-8)
    print(f"numpy.linalg.lstsq: {t_lstsq:.6f} с")
    print(f"Сверка с lstsq: {'OK' if ok else 'ОШИБКА'}, max |diff| = {max_diff:.3e}")

    np.savetxt(data_dir / "Results_cg_full.dat", x_full, fmt="%.15e")

    info = {
        "M": M, "N": N, "size": size,
        "t_read": t_read,
        "t_kernel": t_kernel,
        "t_lstsq": t_lstsq,
        "iters": iters,
        "converged": converged,
        "final_r_norm": float(np.sqrt(r_norm_sq)),
        "max_diff": max_diff,
        "ok": ok,
        "tol": tol,
        "max_iter": max_iter,
        "alpha_reg": alpha_reg,
        "blas_threads": os.environ["OMP_NUM_THREADS"],
    }
    (data_dir / "Time_cg_full.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")
    print(f"Результат сохранён: {data_dir / 'Results_cg_full.dat'}")

    csv_path = data_dir / "timings.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["program", "procs", "M", "N", "t_kernel", "iters", "ok"])
        w.writerow(["cg_full", size, M, N, f"{t_kernel:.9f}", iters, int(ok)])


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(
        description="MPI: полная версия метода сопряжённых градиентов")
    parser.add_argument("data_dir", help="папка с данными или имя набора, например 1000x500")
    parser.add_argument("--tol", type=float, default=1e-10,
                        help="критерий остановки по норме невязки ||r|| < tol")
    parser.add_argument("--max-iter", type=int, default=1000,
                        help="максимальное число итераций")
    parser.add_argument("--alpha", type=float, default=0.0,
                        help="параметр регуляризации по Тихонову (alpha >= 0)")
    args = parser.parse_args()

    try:
        data_dir = resolve_dir(args.data_dir)
        run(comm, data_dir, args.max_iter, args.tol, args.alpha)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)


if __name__ == "__main__":
    main()
