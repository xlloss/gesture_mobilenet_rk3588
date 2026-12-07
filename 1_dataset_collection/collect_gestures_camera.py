#!/usr/bin/env python3
"""
Hand Gesture (1~5) Dataset Collection Tool (USB Camera)
=======================================================
Instructions:
1. A green ROI (Region of Interest) box will appear in the center of the screen upon launch.
2. Place your hand inside the green box and make a gesture from 1 to 5.
3. Press number keys '1' ~ '5': Capture a single image and save it to the corresponding folder (dataset/1 ~ dataset/5).
4. Press 'a' key: Toggle "Continuous Auto-Capture Mode" (use number keys to select the target class).
5. Press 'q' or ESC key: Exit the program and package the dataset into dataset.zip (ready for Google Colab upload).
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
    print(f"\n[INFO] Packaging dataset into {zip_path} ...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(base_dir):
            for file in files:
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, os.path.dirname(base_dir))
                    zf.write(full_path, rel_path)
    print(f"[INFO] Packaging complete! Please upload {zip_path} to Google Colab for training.")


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
        print(f"[ERROR] Unable to open camera (device={args.camera}). Please check if the USB Camera is connected!")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    auto_mode = False
    current_cls = "1"
    last_save_time = 0.0
    save_interval = 0.15  # Auto-capture interval: 0.15 seconds

    print("====================================================")
    print(" Hand Gesture (1~5) Dataset Collection Tool Started")
    print(" - Press '1' ~ '5'    : Switch gesture class and capture one image")
    print(" - Press 'a'          : Toggle 'Auto-Capture Mode'")
    print(" - Press 'z'          : Package dataset.zip immediately")
    print(" - Press 'q' or ESC   : Exit program")
    print("====================================================")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame from camera")
            break

        # Mirror flip for more intuitive operation
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Calculate center ROI box coordinates
        roi_s = min(args.roi_size, h - 40, w - 40)
        x1 = (w - roi_s) // 2
        y1 = (h - roi_s) // 2
        x2 = x1 + roi_s
        y2 = y1 + roi_s

        # Extract clean ROI image (without bounding box or overlay text)
        roi_img = frame[y1:y2, x1:x2].copy()

        # Auto-capture saving
        now = time.time()
        if auto_mode and (now - last_save_time >= save_interval):
            resized = cv2.resize(roi_img, (args.img_size, args.img_size))
            filename = f"gesture_{current_cls}_{int(now * 1000)}.jpg"
            save_path = os.path.join(args.out_dir, current_cls, filename)
            cv2.imwrite(save_path, resized)
            last_save_time = now

        # Draw UI overlay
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
            print(f"[INFO] Auto-Capture Mode: {'ON' if auto_mode else 'OFF'} (Current Class: {current_cls})")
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
