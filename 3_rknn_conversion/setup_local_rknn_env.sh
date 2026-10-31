#!/usr/bin/env bash
# ==============================================================================
# 在 Docker (cadtc-rknntoolkit2-20260403) 中檢查或更新 Conda 環境 (rknn-toolkit2 2.3.2)
# ==============================================================================
set -e

CONTAINER_NAME="cadtc-rknntoolkit2-20260403"
CONDA_ENV="toolkit2"

echo "[1/2] 啟動 Docker Container: ${CONTAINER_NAME} ..."
docker start "${CONTAINER_NAME}" >/dev/null

echo "[2/2] 檢查容器內 Conda (/home/cadtc/anaconda3) 與 ${CONDA_ENV} 環境..."
docker exec -it "${CONTAINER_NAME}" bash -c "
    source /home/cadtc/anaconda3/etc/profile.d/conda.sh
    conda info --envs
    conda activate ${CONDA_ENV}
    python --version
    pip list | grep rknn
    python -c 'from rknn.api import RKNN; print(\"[OK] Docker Conda 環境 (${CONDA_ENV}) RKNN-Toolkit2 2.3.2 運作正常！\")'
"
echo ""
echo "=============================================================================="
echo " 若您想手動進入此 Docker + Conda 環境操作，請執行："
echo "   docker start ${CONTAINER_NAME}"
echo "   docker exec -it ${CONTAINER_NAME} bash"
echo "   conda activate ${CONDA_ENV}"
echo "   cd /media/gesture_mobilenet_rk3588/3_rknn_conversion"
echo "=============================================================================="
