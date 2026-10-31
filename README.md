# RK3588 手勢辨識 (1~5) 完整實戰專案 (MobileNetV2 -> ONNX -> RKNN -> USB Camera)

本專案已為您整理好從 **資料集採集**、**Google Colab 訓練 MobileNetV2**、**本地 Linux 主機轉換 RKNN 模型** 到 **RK3588 板端 USB Camera 即時推論** 的完整程式碼與 SDK 安裝包。

---

## 目錄結構

```text
/media/slash/500G_NTFS/gesture_mobilenet_rk3588/
├── 1_dataset_collection/
│   └── collect_gestures_camera.py                  # [步驟 1] USB Camera 手勢 1~5 採集與自動打包工具
├── 2_colab_training/
│   └── Train_Gesture_1_to_5_MobileNetV2_Colab.ipynb # [步驟 2] Google Colab 訓練與 ONNX 匯出 Notebook
├── 3_rknn_conversion/
│   ├── setup_local_rknn_env.sh                     # [步驟 3-1] 檢查/啟動 Docker (cadtc-rknntoolkit2-20260403) 內的 Conda 環境
│   ├── run_docker_conda_convert.sh                 # [步驟 3-2] 一鍵透過 Docker + Conda (toolkit2) 執行 ONNX -> RKNN 轉換
│   ├── requirements_cp38-2.3.2.txt                 # 從 rknn-toolkit2-2.3.2.zip 解壓出的官方依賴表
│   ├── rknn_toolkit2-2.3.2-cp38-...x86_64.whl      # 從 rknn-toolkit2-2.3.2.zip 解壓出的本地轉換套件 (Python 3.8)
│   └── convert_onnx_to_rknn.py                     # ONNX 轉 RK3588 RKNN 核心腳本 (含 INT8 量化與模擬器驗證)
└── 4_rk3588_camera_test/
    ├── rk3588_gesture_camera.py                    # [步驟 4] RK3588 板端 USB Camera 即時手勢辨識主程式
    ├── labels.txt                                  # 類別標籤 (1~5)
    └── rknn_toolkit_lite2-2.3.2-*_aarch64.whl      # 從 rknn-toolkit2-2.3.2.zip 解壓出的板端 NPU 推論套件 (支援 cp37~cp312)
```

---

## 逐一執行步驟指南

### 項目 1 & 2：準備「手勢 1~5」資料集（二選一）

- **方式 A（推薦：使用攝影機錄製自己的手勢 1~5）**：
  1. 在接有 USB Camera 的電腦上執行：
     ```bash
     cd /media/slash/500G_NTFS/gesture_mobilenet_rk3588/1_dataset_collection
     python3 collect_gestures_camera.py --camera 0
     ```
  2. 將手放進畫面中央的**綠色方框 (ROI)**，按鍵盤數字鍵 `1` ~ `5` 拍照（或按 `a` 開啟連續自動拍照，每類建議拍 100~200 張不同角度/光線的照片）。
  3. 按 `q` 離開時，程式會自動產生 `dataset.zip`。

- **方式 B（直接使用公開手勢資料集）**：
  - 不需先拍照，直接進入下一步，Colab Notebook 若沒偵測到 `dataset.zip`，會自動從 GitHub 下載開源的 `Sign-Language-Digits-Dataset` 並取出手勢 `1 ~ 5`。

---

### 項目 3, 4, 5：在 Google Colab 訓練 MobileNetV2 並匯出 ONNX

1. 打開瀏覽器前往 [Google Colab](https://colab.research.google.com/)。
2. 點選 **「上傳 (Upload)」**，選擇本專案的：
   `2_colab_training/Train_Gesture_1_to_5_MobileNetV2_Colab.ipynb`
3. 點選上方選單 **「執行階段 (Runtime)」 -> 「變更執行階段類型」 -> 選擇「T4 GPU」**。
4. 若您有自製 `dataset.zip`，將它拖曳上傳到 Colab 左側檔案區 (`/content/dataset.zip`)。
5. 依序執行 Notebook 中的 Step 1 ~ Step 6：
   - 自動載入 **預訓練 MobileNetV2** 並微調分類頭為 5 類 (`1~5`)。
   - 訓練完成後，自動匯出固定維度 `(1, 3, 224, 224)` 的 **`gesture_mobilenet_v2.onnx`**、**`labels.txt`** 以及供 RKNN INT8 量化校準用的 **`calib_imgs.zip`**。
6. 將下載回來的 `gesture_mobilenet_v2.onnx` 與 `calib_imgs.zip` 放到本地目錄：
   `/media/slash/500G_NTFS/gesture_mobilenet_rk3588/3_rknn_conversion/`

---

### 項目 6：在 Docker (`cadtc-rknntoolkit2-20260403`) + Conda 環境中將 ONNX 轉換為 RK3588 `.rknn` 模型

您的 Docker 容器 **`cadtc-rknntoolkit2-20260403`** 內已經安裝好 Anaconda (`/home/cadtc/anaconda3`)，且內建 **`toolkit2`** 與 **`rknpu_toolkit2`** 兩個 Conda 虛擬環境（皆已預先安裝好 **`rknn-toolkit2 2.3.2`**）。
此外，該容器已將主機的 `/home/slash` 掛載至容器內的 `/media`，專案已同步至 `/home/slash/gesture_mobilenet_rk3588`（容器內路徑為 `/media/gesture_mobilenet_rk3588`）。

- **方式 A（推薦：在主機上一鍵呼叫 Docker + Conda 轉換）**：
  將 Colab 下載的 `gesture_mobilenet_v2.onnx` 與 `calib_imgs.zip` 放入 `3_rknn_conversion/` 後，直接執行：
  ```bash
  cd /media/slash/500G_NTFS/gesture_mobilenet_rk3588/3_rknn_conversion
  bash run_docker_conda_convert.sh
  ```
  此腳本會自動啟動 `cadtc-rknntoolkit2-20260403` 容器、切換至 Conda `toolkit2` 環境執行 `convert_onnx_to_rknn.py`，並把轉好的 `gesture_mobilenet_v2.rknn` 自動複製回 `3_rknn_conversion/` 與 `4_rk3588_camera_test/`。

- **方式 B（手動進入 Docker 容器操作 Conda）**：
  ```bash
  docker start cadtc-rknntoolkit2-20260403
  docker exec -it cadtc-rknntoolkit2-20260403 bash
  conda activate toolkit2
  cd /media/gesture_mobilenet_rk3588/3_rknn_conversion
  python convert_onnx_to_rknn.py --onnx gesture_mobilenet_v2.onnx --rknn gesture_mobilenet_v2.rknn
  ```

---

### 項目 7：在 RK3588 接上 USB Camera 測試手勢辨識 1~5

1. **將 `4_rk3588_camera_test/` 整個資料夾傳送到 RK3588 開發板**（可使用 `scp`、ADB 或隨身碟）：
   ```bash
   scp -r /media/slash/500G_NTFS/gesture_mobilenet_rk3588/4_rk3588_camera_test root@<RK3588_IP>:/root/
   ```
2. **在 RK3588 板端安裝 `rknn-toolkit-lite2` 與 OpenCV**：
   ```bash
   cd /root/4_rk3588_camera_test
   # 查看板端 Python 版本 (例如 Python 3.8 則安裝 cp38 的 whl，Python 3.10 則安裝 cp310 的 whl)
   python3 --version
   pip3 install rknn_toolkit_lite2-2.3.2-cp38-cp38-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
   sudo apt-get update && sudo apt-get install -y python3-opencv python3-numpy v4l-utils
   ```
3. **確認 USB Camera 設備編號並啟動即時辨識**：
   ```bash
   # 查看 USB Camera 對應的 /dev/videoX 編號
   v4l2-ctl --list-devices

   # 啟動 NPU 即時手勢辨識 (若 USB Camera 為 /dev/video0 則 --camera 0，若為 /dev/video11 則 --camera 11)
   python3 rk3588_gesture_camera.py --model gesture_mobilenet_v2.rknn --camera 0
   ```
   > **提示**：若您是透過純 SSH 連線且沒有外接螢幕，可加上 `--headless` 參數，推論耗時、FPS 與辨識出的手勢 `1~5` 就會直接在終端機即時刷新顯示！

