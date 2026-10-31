#!/usr/bin/env python3
"""
將 Colab 訓練匯出的 MobileNetV2 ONNX 模型轉換為 RK3588 RKNN 模型
================================================================
使用方式：
  1. 將 Colab 下載的 `gesture_mobilenet_v2.onnx` 與 `calib_imgs.zip` 放入本目錄。
  2. 執行轉換：`python convert_onnx_to_rknn.py`
"""

import os
import sys
import zipfile
import argparse
import numpy as np
import cv2
from rknn.api import RKNN


# ImageNet 標準正規化參數 (對應 0~255 輸入像素值)
# PyTorch: (x / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
# 等價於: (x - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
MEAN_VALUES = [[123.675, 116.28, 103.53]]
STD_VALUES = [[58.395, 57.12, 57.375]]


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def check_onnx_integrity(onnx_path):
    """檢查 ONNX 模型檔案完整性與大小"""
    if not os.path.exists(onnx_path):
        print(f"[ERROR] 找不到 ONNX 模型：{onnx_path}")
        return False

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[INFO] ONNX 模型大小: {size_mb:.2f} MB")

    if size_mb < 2.0:
        print("=" * 70)
        print(f"[嚴重警告] 偵測到 {onnx_path} 只有 {size_mb:.2f} MB！")
        print("正常的 MobileNetV2 包含權重應該約 9 ~ 14 MB。")
        print("這代表在 Colab 匯出時，權重被拆分成了外部檔案 (如 gesture_mobilenet_v2.onnx.data)。")
        print("如果直接轉換，RKNN 會載入隨機亂數權重 (Generate random data for test)，")
        print("導致轉出來的模型準確度為 0！")
        print("請重新使用更新後的 Colab Notebook 重新匯出完整的 ONNX 模型。")
        print("=" * 70)
        return False
    return True


def prepare_calibration_dataset(calib_zip="calib_imgs.zip"):
    """
    解壓縮並自動校正校準集圖片路徑，產生保證有效、使用絕對路徑的 dataset_rknn.txt
    避免相對路徑拼接多一層目錄的錯誤 (例如 calib_imgs/calib_imgs/xxx.jpg)
    """
    if os.path.exists(calib_zip):
        print(f"[INFO] 偵測到 {calib_zip}，正在解壓縮量化校準圖片...")
        with zipfile.ZipFile(calib_zip, "r") as zf:
            zf.extractall(".")

    # 搜尋所有可能的校準圖片
    valid_images = []
    search_dirs = ["calib_imgs", "."]
    for d in search_dirs:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")) and f.startswith("calib_"):
                    full_p = os.path.abspath(os.path.join(d, f))
                    valid_images.append(full_p)

    # 若特定名稱找不到，抓取 calib_imgs 下任何 jpg 圖片
    if not valid_images and os.path.isdir("calib_imgs"):
        for root, _, files in os.walk("calib_imgs"):
            for f in files:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    valid_images.append(os.path.abspath(os.path.join(root, f)))

    if valid_images:
        out_txt = os.path.abspath("dataset_rknn.txt")
        with open(out_txt, "w") as f:
            for img_p in valid_images:
                f.write(f"{img_p}\n")
        print(f"[INFO] 已自動修復校準圖片清單 ({len(valid_images)} 張有效圖片，使用絕對路徑)：{out_txt}")
        return out_txt

    return None


def main():
    parser = argparse.ArgumentParser(description="Convert MobileNetV2 ONNX to RK3588 RKNN")
    parser.add_argument("--onnx", type=str, default="gesture_mobilenet_v2.onnx", help="Input ONNX model path")
    parser.add_argument("--rknn", type=str, default="gesture_mobilenet_v2.rknn", help="Output RKNN model path")
    parser.add_argument("--target", type=str, default="rk3588", help="Target RKNPU platform (default: rk3588)")
    parser.add_argument("--fp16", action="store_true", help="Disable INT8 quantization and build FP16 model instead")
    parser.add_argument("--test-img", type=str, default="", help="Optional test image for simulator verification")
    args = parser.parse_args()

    # 檢查 ONNX 檔案
    if not os.path.exists(args.onnx):
        print(f"[ERROR] 找不到 ONNX 模型：{args.onnx}")
        print("請先從 Google Colab 下載 gesture_mobilenet_v2.onnx 並放入此目錄！")
        sys.exit(1)

    # 檢查權重完整性
    if not check_onnx_integrity(args.onnx):
        sys.exit(1)

    # 準備校準資料集
    dataset_txt = prepare_calibration_dataset()
    do_quant = not args.fp16
    if do_quant and dataset_txt is None:
        print("[WARN] 找不到校準圖片，將改用 FP16 模式轉換 (do_quantization=False)。")
        do_quant = False

    rknn = RKNN(verbose=False)

    # 1. 設定模型預處理與目標平台 (RK3588)
    print(f"--> [1/4] Configuring RKNN for target_platform='{args.target}' (INT8 Quantization={do_quant})")
    rknn.config(
        mean_values=MEAN_VALUES,
        std_values=STD_VALUES,
        target_platform=args.target,
    )

    # 2. 載入 ONNX 模型 (固定輸入 shape: 1x3x224x224)
    print(f"--> [2/4] Loading ONNX model: {args.onnx}")
    ret = rknn.load_onnx(
        model=args.onnx,
        inputs=["input"],
        input_size_list=[[1, 3, 224, 224]],
    )
    if ret != 0:
        print("[ERROR] load_onnx 失敗！")
        sys.exit(ret)

    # 3. 建置與量化 RKNN 模型
    print("--> [3/4] Building RKNN model...")
    ret = rknn.build(do_quantization=do_quant, dataset=dataset_txt if do_quant else None)
    if ret != 0:
        print("[ERROR] build RKNN 失敗！")
        sys.exit(ret)

    # 4. 匯出 .rknn 檔案
    print(f"--> [4/4] Exporting RKNN model to: {args.rknn}")
    ret = rknn.export_rknn(args.rknn)
    if ret != 0:
        print("[ERROR] export_rknn 失敗！")
        sys.exit(ret)

    print(f"\n[SUCCESS] RKNN 模型轉換完成：{os.path.abspath(args.rknn)}")

    # 5. (選用) 在 PC 模擬器上進行推論驗證
    test_img_path = args.test_img
    if not test_img_path and dataset_txt and os.path.exists(dataset_txt):
        with open(dataset_txt, "r") as f:
            first_line = f.readline().strip()
            if os.path.exists(first_line):
                test_img_path = first_line

    if test_img_path and os.path.exists(test_img_path):
        print(f"\n--> [Simulator Test] 使用測試圖片驗證模擬器推論: {test_img_path}")
        ret = rknn.init_runtime()
        if ret == 0:
            img_bgr = cv2.imread(test_img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_rgb = cv2.resize(img_rgb, (224, 224))
            input_data = np.expand_dims(img_rgb, axis=0)
            outputs = rknn.inference(inputs=[input_data], data_format=["nhwc"])
            probs = softmax(outputs[0][0])
            top1_idx = int(np.argmax(probs))
            classes = ["1", "2", "3", "4", "5"]
            print(f"    預測結果: 手勢 [{classes[top1_idx]}] (信心度: {probs[top1_idx]*100:.2f}%)")
            print(f"    各類機率: { {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))} }")

    rknn.release()


if __name__ == "__main__":
    main()
