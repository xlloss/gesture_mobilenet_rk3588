#!/usr/bin/env bash
# ==============================================================================
# 使用 Docker (cadtc-rknntoolkit2-20260403) + Conda (toolkit2 / rknn-toolkit2 2.3.2)
# 將 ONNX 模型轉換為 RK3588 RKNN 模型
# ==============================================================================
set -e

CONTAINER_NAME="cadtc-rknntoolkit2-20260403"
CONDA_ENV="toolkit2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_SHARE_DIR="/home/slash/gesture_mobilenet_rk3588/3_rknn_conversion"
CONTAINER_WORK_DIR="/media/gesture_mobilenet_rk3588/3_rknn_conversion"

echo "[1/4] 確保 Docker container (${CONTAINER_NAME}) 啟動中..."
if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    docker start "${CONTAINER_NAME}"
fi

echo "[2/4] 同步轉換檔案至容器掛載目錄 (${HOST_SHARE_DIR})..."
mkdir -p "${HOST_SHARE_DIR}"
if [ "${SCRIPT_DIR}" != "${HOST_SHARE_DIR}" ]; then
    cp -ru "${SCRIPT_DIR}/"* "${HOST_SHARE_DIR}/"
fi

echo "[3/4] 在容器內啟動 Conda (${CONDA_ENV}) 並執行 ONNX -> RKNN 轉換..."
docker exec -it "${CONTAINER_NAME}" bash -c "
    source /home/cadtc/anaconda3/etc/profile.d/conda.sh && \
    conda activate ${CONDA_ENV} && \
    cd ${CONTAINER_WORK_DIR} && \
    python convert_onnx_to_rknn.py \"\$@\"
" -- "$@"

echo "[4/4] 將產生的 .rknn 模型同步回專案目錄..."
if [ "${SCRIPT_DIR}" != "${HOST_SHARE_DIR}" ] && [ -f "${HOST_SHARE_DIR}/gesture_mobilenet_v2.rknn" ]; then
    cp -f "${HOST_SHARE_DIR}/gesture_mobilenet_v2.rknn" "${SCRIPT_DIR}/"
    cp -f "${HOST_SHARE_DIR}/gesture_mobilenet_v2.rknn" "${SCRIPT_DIR}/../4_rk3588_camera_test/"
    echo "[SUCCESS] 已同步 gesture_mobilenet_v2.rknn 至:"
    echo "  - ${SCRIPT_DIR}/gesture_mobilenet_v2.rknn"
    echo "  - ${SCRIPT_DIR}/../4_rk3588_camera_test/gesture_mobilenet_v2.rknn"
fi

