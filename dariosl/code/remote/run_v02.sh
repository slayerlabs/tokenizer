#!/bin/bash
# Uruchomienie rundy v0.2 na maszynie CPU. Uzycie (z katalogu rozpakowanej paczki):
#   nohup remote/run_v02.sh > run.log 2>&1 &
# Zmienne: GRID (siatka, domyslnie remote/grid_r1.json), DRY=1 (suchy przebieg: 20 MB na wariant, male slowniki),
#          MB, MAX_PAR, RAM_PER_BUILD_GB, RESERVE_GB, RESULTS, ONLY=V1,K0, SKIP_PIP=1 (uzyj PYTHON z otoczenia), SKIP_DATA=1
# Podglad: cat results/STATUS ; cat results/STATUS.json ; results/summary.md. Koniec: plik DONE (albo FAILED) obok katalogu results.
set -euo pipefail
cd "$(dirname "$0")/.."
export GRID="${GRID:-remote/grid_r1.json}"
export TOKENIZERS_PARALLELISM=true
# generator syntetycznych notacji liczy znaczniki czasu w strefie lokalnej; dev w manifescie zbudowano w Europe/Warsaw
export TZ="${TZ:-Europe/Warsaw}"
[ -e "/usr/share/zoneinfo/$TZ" ] || { echo "brak /usr/share/zoneinfo/$TZ: apt-get install -y tzdata"; exit 1; }
mkdir -p results

phase() { echo "[$(date +%T)] $*"; }

# 1. srodowisko Pythona (venv z przypietymi wersjami; Python >= 3.11, zalecany 3.12)
if [ "${SKIP_PIP:-0}" != "1" ]; then
  PYBIN="${PYTHON_BIN:-$(command -v python3.12 || echo python3)}"
  "$PYBIN" - <<'PYCHK'
import sys
if sys.version_info < (3, 11):
    sys.exit(f"Python {sys.version.split()[0]} jest za stary (potrzeba >= 3.11; zalecany 3.12): ustaw PYTHON_BIN")
try:
    import venv, ensurepip  # noqa: F401
except ImportError:
    sys.exit("brak modulu venv/ensurepip: apt install python3-venv (albo ustaw PYTHON_BIN na Pythona z venv)")
PYCHK
  if [ ! -x .venv/bin/python ]; then
    phase "tworze venv ($($PYBIN --version))"
    "$PYBIN" -m venv .venv
  fi
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -r remote/requirements.txt
  export PYTHON="$PWD/.venv/bin/python"
else
  export PYTHON="${PYTHON:-python3}"
fi
export PYTHONPATH="$PWD/src"
"$PYTHON" -c "import tokenizers, regex, numpy, pyarrow, huggingface_hub; print('tokenizers', tokenizers.__version__, 'regex', regex.__version__)"

# 2. kontrola zasobow
# (RAM i rdzenie z uwzglednieniem limitow kontenera: cgroup, sched_getaffinity)
SIZING=$("$PYTHON" remote/orchestrate.py --sizing)
phase "wymiarowanie: $SIZING"
DISK_GB=$(df -Pk . | awk 'NR==2 {printf "%d", $4/1048576}')
RAM_GB=$("$PYTHON" -c "import json,sys; print(int(json.loads(sys.argv[1])['ram_gb']))" "$SIZING")
phase "wolny dysk: ${DISK_GB} GB"
if [ "${DRY:-0}" != "1" ]; then
  [ "$DISK_GB" -ge 100 ] || { echo "za malo dysku (potrzeba ok. 100 GB, jest ${DISK_GB})"; exit 2; }
  [ "$RAM_GB" -ge 64 ] || { echo "za malo RAM (potrzeba min. 64 GB na jedna budowe z zapasem; zalecane 256)"; exit 2; }
fi

# 3. szybki autotest kodu (kilkanascie sekund)
if [ "${SKIP_SELFTEST:-0}" != "1" ] && [ -d tests ]; then
  phase "autotest"
  "$PYTHON" -m pytest -q -x tests/test_super_parts.py tests/test_bgates.py tests/test_eval7.py tests/test_fetch_eval7.py tests/test_grid.py 2>&1 | tail -3
fi

# 4. orkiestrator (dane, kolejka budow, bramki, ocena, analiza regresji)
phase "orkiestrator, siatka ${GRID}"
exec "$PYTHON" remote/orchestrate.py
