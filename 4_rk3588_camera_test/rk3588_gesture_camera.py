#!/usr/bin/env python3
"""
RK3588 板端 USB Camera 即時手勢辨識 (1~5)
===========================================
執行環境：RK3588 (Ubuntu / Debian aarch64)
支援模式：
  1. Console 純文字儀表板模式 (無外接螢幕 / SSH 連線，自動偵測或 --headless)
  2. GUI 視窗模式 (外接螢幕 / 桌面環境)

特性：
  - 具備「無手勢自動判定與機率歸零」機制：
    當未辨識到手勢或信心度不足時，辨識結果顯示為「None (未偵測到手勢)」，
    且所有類別的機率分布一律歸零 (0.0%)！

使用方式：
  python3 rk3588_gesture_camera.py --model gesture_mobilenet_v2.rknn --camera 0
"""

import os
import sys
import time
import signal
import argparse
from collections import deque
import numpy as np
import cv2

try:
    from rknnlite.api import RKNNLite
except ImportError:
    print("[ERROR] 尚未安裝 rknn-toolkit-lite2！")
    print("請在 RK3588 板端執行：pip3 install rknn_toolkit_lite2-2.3.2-cp38-cp38-manylinux_2_17_aarch64.manylinux2014_aarch64.whl (依板端 Python 版本選擇)")
    sys.exit(1)


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def load_labels(label_path):
    if os.path.exists(label_path):
        with open(label_path, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
        if labels:
            return labels
    return ["1", "2", "3", "4", "5"]


def render_ascii_bar(prob, length=20):
    """產生終端機用的 ASCII 機率長條圖"""
    filled = int(round(prob * length))
    bar = "=" * filled + " " * (length - filled)
    return f"[{bar}]"


def print_console_dashboard(pred_label, confidence, infer_ms, fps, labels, display_probs, top1_idx, camera_id, is_detected):
    """在 Linux Console / 終端機上原地刷新顯示豐富手勢狀態"""
    # ANSI Escape: \033[H (移動游標到左上角), \033[J (清除游標後內容)
    output = []
    output.append("\033[H\033[J")
    output.append("==================== RK3588 NPU 手勢辨識 (1~5) ====================")
    output.append(f" 攝影機設備 : /dev/video{camera_id} | 運算核心: RK3588 NPU_CORE_0")
    output.append(f" NPU 推論耗時: {infer_ms:5.2f} ms     | 系統幀率: {fps:5.1f} FPS")
    
    if is_detected:
        output.append(f" 當前判定手勢: \033[1;32m【 手勢 {pred_label} 】\033[0m (信心度: {confidence*100:5.1f}%)")
    else:
        output.append(f" 當前判定手勢: \033[1;30m【 未偵測到手勢 (None) 】\033[0m (辨識機率:   0.0%)")
    
    output.append("------------------------------------------------------------------")
    output.append(" 類別機率分布 (1 ~ 5):")
    for i, cls_name in enumerate(labels):
        p = float(display_probs[i])
        bar_str = render_ascii_bar(p, length=24)
        if is_detected and i == top1_idx:
            # 高亮顯示當前判定類別
            output.append(f"   \033[1;32m手勢 [{cls_name}]\033[0m : {bar_str}  {p*100:5.1f}%  \033[1;32m<-- 偵測中\033[0m")
        else:
            output.append(f"   手勢 [{cls_name}] : {bar_str}  {p*100:5.1f}%")
    output.append("==================================================================")
    output.append(" 操作提示: 將手面向鏡頭比出數字 1~5，按 [Ctrl + C] 離開程式")
    
    sys.stdout.write("\n".join(output) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="RK3588 USB Camera Gesture Recognition (1-5)")
    parser.add_argument("--model", type=str, default="gesture_mobilenet_v2.rknn", help="Path to .rknn model")
    parser.add_argument("--labels", type=str, default="labels.txt", help="Path to labels.txt")
    parser.add_argument("--camera", type=int, default=0, help="USB Camera /dev/videoX index (default: 0)")
    parser.add_argument("--img-size", type=int, default=224, help="Model input size (default: 224)")
    parser.add_argument("--roi-size", type=int, default=300, help="Screen ROI box size (default: 300)")
    parser.add_argument("--smooth-window", type=int, default=5, help="Temporal smoothing frame window (default: 5)")
    parser.add_argument("--conf-thres", type=float, default=0.70, help="Confidence threshold to declare valid gesture (default: 0.70)")
    parser.add_argument("--margin-thres", type=float, default=0.20, help="Top1 vs Top2 probability margin threshold (default: 0.20)")
    parser.add_argument("--headless", action="store_true", help="Force headless console mode (do not open GUI window)")
    parser.add_argument("--line-mode", action="store_true", help="Print single-line streaming logs instead of dashboard")
    args = parser.parse_args()

    # 自動判斷是否有圖形介面 (DISPLAY)
    has_display = bool(os.environ.get("DISPLAY")) and not args.headless

    if not os.path.exists(args.model):
        print(f"[ERROR] 找不到 RKNN 模型檔案：{args.model}")
        sys.exit(1)

    labels = load_labels(args.labels)

    # 1. 初始化 RKNNLite 並綁定 RK3588 NPU Core 0
    rknn_lite = RKNNLite(verbose=False)
    print(f"--> [1/2] 載入 RKNN 模型: {args.model}")
    ret = rknn_lite.load_rknn(args.model)
    if ret != 0:
        print("[ERROR] load_rknn 失敗！")
        sys.exit(ret)

    print("--> [2/2] 初始化 RK3588 NPU 執行環境 (NPU_CORE_0)...")
    ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
    if ret != 0:
        print("[ERROR] init_runtime 失敗！請確認板端 /usr/lib/librknnrt.so 是否存在且正常。")
        sys.exit(ret)

    # 2. 開啟 USB Camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] 無法開啟 USB Camera (index={args.camera})！")
        print("提示：可在板端執行 `v4l2-ctl --list-devices` 或 `ls /dev/video*` 查看攝影機編號。")
        rknn_lite.release()
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 註冊 Ctrl+C 信號處理
    running = True
    def sigint_handler(sig, frame):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, sigint_handler)

    prob_history = deque(maxlen=max(1, args.smooth_window))
    prev_time = time.time()
    last_console_print = 0.0

    print("[INFO] 攝影機與 NPU 啟動成功！即將開始手勢辨識...")
    time.sleep(1)

    try:
        while running:
            ret, frame = cap.read()
            if not ret:
                print("\n[WARN] 無法讀取攝影機畫面，稍候重試...")
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # 取出畫面中央 ROI 區域 (與採集/訓練一致)
            roi_s = min(args.roi_size, h - 40, w - 40)
            x1 = (w - roi_s) // 2
            y1 = (h - roi_s) // 2
            x2 = x1 + roi_s
            y2 = y1 + roi_s
            roi_bgr = frame[y1:y2, x1:x2]

            # 影像前處理: BGR -> RGB, Resize 224x224, NHWC (1, 224, 224, 3) uint8
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            input_img = cv2.resize(roi_rgb, (args.img_size, args.img_size))
            input_data = np.expand_dims(input_img, axis=0)

            # NPU 推論
            t0 = time.time()
            outputs = rknn_lite.inference(inputs=[input_data], data_format=["nhwc"])
            infer_ms = (time.time() - t0) * 1000.0

            logits = outputs[0][0]
            probs = softmax(logits)
            prob_history.append(probs)

            # 多幀移動平均平滑
            avg_probs = np.mean(prob_history, axis=0)
            sorted_indices = np.argsort(avg_probs)
            top1_idx = int(sorted_indices[-1])
            top2_idx = int(sorted_indices[-2]) if len(sorted_indices) > 1 else -1

            top1_prob = float(avg_probs[top1_idx])
            top2_prob = float(avg_probs[top2_idx]) if top2_idx >= 0 else 0.0
            margin = top1_prob - top2_prob

            # -------------------------------------------------------------
            # 【無手勢判斷與機率歸零邏輯】
            # 當滿足下列任一條件時，判定為「未偵測到手勢」：
            #   1. 最高信心度低於門檻 (top1_prob < conf_thres)
            #   2. 第一名與第二名差距過小 (margin < margin_thres，代表機率均勻發散無明確手勢)
            # 判定為未偵測到時：標籤設為 "None"，顯示信心度為 0.0%，且所有類別機率強制歸零！
            # -------------------------------------------------------------
            is_detected = (top1_prob >= args.conf_thres) and (margin >= args.margin_thres)

            if is_detected:
                pred_label = labels[top1_idx]
                confidence = top1_prob
                display_probs = avg_probs
            else:
                pred_label = "None"
                confidence = 0.0
                display_probs = np.zeros_like(avg_probs)

            now = time.time()
            fps = 1.0 / max(1e-6, (now - prev_time))
            prev_time = now

            # Console 呈現輸出 (終端機輸出)
            if not has_display or args.headless:
                if args.line_mode:
                    # 單行流式 log 輸出
                    sys.stdout.write(f"\r[NPU {infer_ms:5.2f}ms | {fps:4.1f} FPS] 手勢: {pred_label:^4} ({confidence*100:5.1f}%) | 分布: " +
                                     " ".join([f"{labels[i]}:{float(display_probs[i])*100:.0f}%" for i in range(len(labels))]))
                    sys.stdout.flush()
                else:
                    # 儀表板模式 (節流為每秒約 12 次更新，避免 Console 閃爍)
                    if now - last_console_print >= 0.08:
                        print_console_dashboard(pred_label, confidence, infer_ms, fps, labels, display_probs, top1_idx, args.camera, is_detected)
                        last_console_print = now
                continue

            # 若有外接螢幕 (GUI 視窗模式)
            box_color = (0, 255, 0) if is_detected else (80, 80, 80)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            title_text = f"Gesture: {pred_label} ({confidence*100:.1f}%)" if is_detected else "Gesture: None (0.0%)"
            cv2.putText(frame, title_text, (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.85, box_color, 2)
            perf_text = f"RK3588 NPU: {infer_ms:.2f} ms | FPS: {fps:.1f}"
            cv2.putText(frame, perf_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            for i, cls_name in enumerate(labels):
                p = float(display_probs[i])
                bar_w = int(p * 120)
                by = 70 + i * 30
                cv2.putText(frame, f"[{cls_name}]:", (15, by), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.rectangle(frame, (65, by - 14), (65 + bar_w, by + 2), (0, 200, 0) if (is_detected and i == top1_idx) else (50, 50, 50), -1)
                cv2.putText(frame, f"{p*100:.0f}%", (195, by), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("RK3588 MobileNetV2 Gesture Recognition (1-5)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        print("\n\n[INFO] 正在釋放攝影機與 NPU 資源...")
        cap.release()
        if has_display:
            cv2.destroyAllWindows()
        rknn_lite.release()
        print("[INFO] 程式已安全結束。")


if __name__ == "__main__":
    main()
