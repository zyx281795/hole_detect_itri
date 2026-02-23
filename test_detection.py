#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""測試當前孔洞檢測效果"""

import cv2
import numpy as np
from pathlib import Path
from detection_methods import detect_smart, detect_hough_circles, detect_otsu_components

# 測試圖片路徑
test_images = [
    "test/t_6.png",
    "test/s_1.png",
    "test/t_1.png",
]

print("=" * 60)
print("當前檢測效果測試")
print("=" * 60)

for img_path in test_images:
    if not Path(img_path).exists():
        print(f"[SKIP] {img_path} 不存在")
        continue

    print(f"\n正在測試: {img_path}")
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if gray is None:
        print(f"  [ERROR] 無法讀取圖片")
        continue

    # 測試智能檢測
    mask, contours, polarity, method, characteristics = detect_smart(gray, verbose=False)

    print(f"  檢測結果:")
    print(f"    - 選擇方法: {method}")
    print(f"    - 檢測到孔洞數: {len(contours)}")
    print(f"    - 平均亮度: {characteristics.get('mean_brightness', 0):.1f}")
    print(f"    - 噪點強度: {characteristics.get('noise_level', 0):.1f}")
    print(f"    - 選擇原因: {characteristics.get('selection_reason', 'N/A')}")

    # 測試 HoughCircles
    mask_h, contours_h, _ = detect_hough_circles(gray)
    print(f"    - HoughCircles 檢測數: {len(contours_h)}")

    # 測試 Otsu+連通元件
    mask_o, contours_o, _ = detect_otsu_components(gray)
    print(f"    - Otsu+連通元件 檢測數: {len(contours_o)}")

print("\n" + "=" * 60)
print("測試完成")
print("=" * 60)
