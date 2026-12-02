#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONDONTWRITEBYTECODE=1
export RUFF_NO_CACHE=true
export PIP_NO_CACHE_DIR=1

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp ".env.example" ".env"
fi

echo "=============================================================="
echo "   TURRET MULTI-MISSION // OTOMATIK ORTAM KURULUMU (POSIX)"
echo "=============================================================="
echo

PY_CMD=""
for cand in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 1)" 2>/dev/null; then
            PY_CMD="$cand"
            break
        fi
    fi
done

if [ -z "$PY_CMD" ]; then
    echo "[HATA] Python 3.10 - 3.12 bulunamadi." >&2
    exit 1
fi

echo "[OK] Python bulundu: $("$PY_CMD" -c 'import sys; print(sys.version.split()[0], sys.executable)')"

VENV_PY="venv/bin/python"
if [ ! -x "$VENV_PY" ] || ! "$VENV_PY" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 1)" 2>/dev/null; then
    echo "[1/3] Sanal ortam olusturuluyor (venv)..."
    rm -rf venv
    "$PY_CMD" -m venv venv
else
    echo "[INFO] Mevcut venv kullanilabilir."
fi

echo
echo "[2/3] pip guncelleniyor..."
"$VENV_PY" -B -m pip install --upgrade pip

echo
echo "[3/3] Bagimliliklar ve paket kuruluyor (pyproject.toml, .[all])..."
"$VENV_PY" -B -m pip install -e ".[all]" --extra-index-url https://download.pytorch.org/whl/cpu

echo
echo "[Dogrulama] Temel importlar kontrol ediliyor..."
if ! "$VENV_PY" -B -c "import numpy, cv2, torch, ultralytics, serial, turret_core, turret_fcs, turret_basket, turret_dart; print('[OK] numpy', numpy.__version__, '| opencv', cv2.__version__, '| torch', torch.__version__)"; then
    if [ "$(uname -s)" = "Linux" ]; then
        echo "[UYARI] OpenCV/sistem kutuphanesi yuklenemedi (orn. libGL.so.1 eksik olabilir)." >&2
        echo "        Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0" >&2
    fi
    exit 1
fi

echo
echo "[Webots] Webots kontrolculeri icin runtime.ini yapilandiriliyor..."
"$VENV_PY" -B -m turret_fcs.webots_env

if [ -z "${CI:-}" ] && [ -t 0 ]; then
    echo
    read -r -p "Model agirliklari (best.pt, yolov8n.pt) ve Webots 3B varliklari simdi indirilsin mi? [E/H]: " DL_CHOICE || true
    case "${DL_CHOICE:-E}" in
        [EeYy]*)
            echo "[Indirme] Agirliklar ve Webots 3B varliklari kontrol ediliyor..."
            "$VENV_PY" -B -m turret_fcs.weights --with-webots || {
                echo "[UYARI] Bazi varliklar indirilemedi. Daha sonra su komutla tekrar deneyebilirsiniz:"
                echo "        venv/bin/python -m turret_fcs.weights --with-webots"
            }
            ;;
        *)
            echo "[INFO] Indirme atlandi. Daha sonra su komutla indirebilirsiniz:"
            echo "       venv/bin/python -m turret_fcs.weights --with-webots"
            ;;
    esac
fi

echo
echo "=============================================================="
echo " [TAMAMLANDI] Tum kutuphaneler basariyla kuruldu!"
echo " Baslatma: venv/bin/python -B -m turret_fcs.main"
echo " Testler:  venv/bin/python -B -m pytest tests/ -q"
echo " Lint:     venv/bin/python -B -m ruff check mission_launcher.py turret_core turret_fcs turret_basket turret_dart analysis tests webots"
echo "=============================================================="
