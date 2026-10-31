#!/usr/bin/env python3
"""
手勢 1~5 資料集採集工具 (USB Camera)
===================================
操作說明：
  1. 啟動後畫面中央會出現一個綠色的 ROI (Region of Interest) 方框。
  2. 將手放在綠色方框內，比出 1 ~ 5 的手勢。
  3. 按下鍵盤數字鍵 '1' ~ '5'：單張拍照並存入對應資料夾 (dataset/1 ~ dataset/5)。
  4. 按下 'a' 鍵：切換「連續自動連拍模式」（搭配數字鍵選擇目前要連拍的類別）。
  5. 按下 'q' 或 ESC 鍵：結束程式並打包成 dataset.zip（方便直接上傳 Google Colab）。
"""

import os
import sys
import time
import zipfile
import argparse
import cv2


CLASSES = ["1", "2", "3", "4", "5"]


def create_dirs(base_dir):
    for cls in CLASSES:
        os.makedirs(os.path.join(base_dir, cls), exist_ok=True)


def count_images(base_dir):
    counts = {}
    for cls in CLASSES:
        cls_dir = os.path.join(base_dir, cls)
        if os.path.exists(cls_dir):
            counts[cls] = len([f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        else:
            counts[cls] = 0
    return counts


def zip_dataset(base_dir, zip_path):
    print(f"\n[INFO] 正在將資料集打包為 {zip_path} ...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(base_dir):
            for file in files:
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, os.path.dirname(base_dir))
                    zf.write(full_path, rel_path)
    print(f"[INFO] 打包完成！請將 {zip_path} 上傳至 Google Colab 進行訓練。")


def main():
    parser = argparse.ArgumentParser(description="Collect hand gesture dataset (1-5) via USB Camera")
    parser.add_argument("--camera", type=int, default=0, help="USB Camera device ID (default: 0)")
    parser.add_argument("--out-dir", type=str, default="./dataset", help="Output dataset directory")
    parser.add_argument("--img-size", type=int, default=224, help="Saved image size (default: 224x224)")
    parser.add_argument("--roi-size", type=int, default=300, help="ROI box size on screen (default: 300)")
    args = parser.parse_args()

    create_dirs(args.out_dir)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] 無法開啟攝影機 (device={args.camera})，請確認 USB Camera 是否連接！")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    auto_mode = False
    current_cls = "1"
    last_save_time = 0.0
    save_interval = 0.15  # 連拍間隔 0.15 秒

    print("====================================================")
    print(" 手勢 1~5 資料集採集工具已啟動")
    print(" - 按數字鍵 '1' ~ '5' : 切換手勢類別並儲存一張影像")
    print(" - 按 'a' 鍵          : 開啟/關閉「自動連拍模式」")
    print(" - 按 'z' 鍵          : 立即打包 dataset.zip")
    print(" - 按 'q' 或 ESC      : 離開程式")
    print("====================================================")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] 無法讀取畫面")
            break

        # 鏡像翻轉讓操作更直覺
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # 計算中央 ROI 方框座標
        roi_s = min(args.roi_size, h - 40, w - 40)
        x1 = (w - roi_s) // 2
        y1 = (h - roi_s) // 2
        x2 = x1 + roi_s
        y2 = y1 + roi_s

        # 擷取純淨 ROI 影像 (不包含畫框文字)
        roi_img = frame[y1:y2, x1:x2].copy()

        # 自動連拍儲存
        now = time.time()
        if auto_mode and (now - last_save_time >= save_interval):
            resized = cv2.resize(roi_img, (args.img_size, args.img_size))
            filename = f"gesture_{current_cls}_{int(now * 1000)}.jpg"
            save_path = os.path.join(args.out_dir, current_cls, filename)
            cv2.imwrite(save_path, resized)
            last_save_time = now

        # 繪製 UI 介面
        counts = count_images(args.out_dir)
        box_color = (0, 0, 255) if auto_mode else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        mode_str = f"AUTO REC (Class {current_cls})" if auto_mode else f"MANUAL (Current: {current_cls})"
        cv2.putText(frame, f"Mode: {mode_str}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

        stats_str = " | ".join([f"[{c}]: {counts[c]}" for c in CLASSES])
        cv2.putText(frame, stats_str, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, "Keys: [1-5] Capture/Select  [a] AutoRec  [z] Zip  [q] Quit",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Gesture Dataset Collector (1-5)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in [ord(c) for c in CLASSES]:
            current_cls = chr(key)
            if not auto_mode:
                resized = cv2.resize(roi_img, (args.img_size, args.img_size))
                filename = f"gesture_{current_cls}_{int(time.time() * 1000)}.jpg"
                save_path = os.path.join(args.out_dir, current_cls, filename)
                cv2.imwrite(save_path, resized)
                print(f"[SAVED] {save_path}")
        elif key == ord("a"):
            auto_mode = not auto_mode
            print(f"[INFO] 自動連拍模式: {'開啟' if auto_mode else '關閉'} (目前類別: {current_cls})")
        elif key == ord("z"):
            zip_dataset(args.out_dir, "dataset.zip")
        elif key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    total_imgs = sum(count_images(args.out_dir).values())
    if total_imgs > 0:
        zip_dataset(args.out_dir, "dataset.zip")


if __name__ == "__main__":
    main()

