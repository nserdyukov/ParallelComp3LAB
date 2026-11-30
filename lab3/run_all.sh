#!/bin/bash
# Все замеры для ЛР №3. Запуск из папки lab3:  bash run_all.sh
set -e
cd "$(dirname "$0")"
LOG=run_all.log
: > "$LOG"

SETS="1000x500 2000x1000"

echo "== 1. Замеры cg_full и cg_simple (p = 1, 2, 4) ==" | tee -a "$LOG"
rm -f data/*/timings.csv
for d in $SETS; do
  for prog in cg_full cg_simple; do
    for p in 1 2 4; do
      for k in 1 2 3; do
        mpiexec -n $p python3 ${prog}.py $d --max-iter 200 >> "$LOG"
      done
      echo "готово: $prog, набор $d, p=$p"
    done
  done
done

echo "== 2. Таблица и графики ==" | tee -a "$LOG"
python3 plot.py
