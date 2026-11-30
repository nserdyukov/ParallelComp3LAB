#!/usr/bin/env python3
"""
Читает data/<набор>/timings.csv и Time_*.json, строит:
    report/results.md      - таблица времён, итераций, ускорения
    report/speedup.png     - графики ускорения для full и simple версий
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SETS = ["1000x500", "2000x1000"]
PROCS = [1, 2, 4]
PROGS = {"cg_full": "Полная версия", "cg_simple": "Упрощённая версия"}
COLORS = ["tab:blue", "tab:orange"]


def load(name):
    d = HERE / "data" / name
    best = {}
    with open(d / "timings.csv", newline="") as f:
        # csv reader ожидаем columns: program, procs, M, N, t_kernel, iters, ok ...
        pass
    return best


def main():
    out = HERE / "report"
    out.mkdir(exist_ok=True)

    data = {}
    for s in SETS:
        d = HERE / "data" / s
        timings_csv = d / "timings.csv"
        if not timings_csv.exists():
            continue
        best = {}
        with open(timings_csv, newline="") as f:
            for r in csv.DictReader(f):
                p = int(r["procs"])
                if p not in PROCS:
                    continue
                row = {
                    "t_kernel": float(r["t_kernel"]),
                    "iters": int(r["iters"]),
                    "ok": int(r["ok"])
                }
                cur = best.setdefault((r["program"], p), dict(row))
                if row["t_kernel"] < cur["t_kernel"]:
                    cur.update(row)
        data[s] = best

    if not data:
        print("Нет данных для построения отчета.")
        return

    # ---------- таблица ----------
    lines = [
        "| Набор | Программа | p | Итерации | Время ядра, с | Ускорение | Эффективность |",
        "|---|---|---|---|---|---|---|"
    ]
    for s, best in data.items():
        # База T_seq (p=1) для каждого алгоритма
        t_seqs = {}
        for prog in PROGS:
            if (prog, 1) in best:
                t_seqs[prog] = best[(prog, 1)]["t_kernel"]

        for prog, pname in PROGS.items():
            t_seq = t_seqs.get(prog, None)
            for p in PROCS:
                r = best.get((prog, p))
                if not r:
                    continue
                sp = (t_seq / r["t_kernel"]) if (t_seq and r["t_kernel"] > 0) else 1.0
                eff = sp / p
                lines.append(
                    f"| {s} | {pname} | {p} | {r['iters']} | {r['t_kernel']:.6f} | {sp:.3f} | {eff:.3f} |"
                )

    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---------- график ускорения ----------
    fig, axes = plt.subplots(1, len(data), figsize=(6 * len(data), 4), squeeze=False)
    for ax, (s, best) in zip(axes[0], data.items()):
        for color, (prog, pname) in zip(COLORS, PROGS.items()):
            t_seq = best.get((prog, 1), {}).get("t_kernel", None)
            ps = [p for p in PROCS if (prog, p) in best]
            if t_seq and ps:
                sps = [t_seq / best[(prog, p)]["t_kernel"] for p in ps]
                ax.plot(ps, sps, "-o", color=color, label=pname)
        ax.plot(PROCS, PROCS, "k:", label="идеал y = p")
        ax.set_xticks(PROCS)
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Speedup")
        ax.set_title(f"Набор {s}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "speedup.png", dpi=150)
    print(f"\nСохранено: {out/'results.md'}, {out/'speedup.png'}")


if __name__ == "__main__":
    main()
