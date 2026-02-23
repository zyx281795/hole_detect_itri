#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置檔案
"""

import os
from pathlib import Path

# =========================
# 1) 使用者設定
# =========================
# IMAGE_PATH = Path(r"D:\work\2025_ITRI_Intern\working\New Task\script\detect\test\t_6.png") #推理的圖片
IMAGE_PATH = None
OUTDIR = Path(r"D:\work\2025_ITRI_Intern\working\New Task\sum\result") #儲存路徑
BATCH_DIR = Path(r"D:\work\2025_ITRI_Intern\working\New Task\sum")             # 設定批次資料夾路徑或 None         # 設定批次資料夾路徑或 None
# BATCH_DIR = None
# BATCH_GLOB = "*.tif"
BATCH_GLOB = "*.png"

CSV_MEAS_PATH = Path(r"D:\work\2025_ITRI_Intern\working\New Task\all sample\sample\b_20250905-hq6-0.758-size.csv") #孔洞對應到的數值

GRID_ROWS = None
GRID_COLS = None

FONT_SCALE = 0.6
THICKNESS = 2

# =========================
# 2) 推理/偵測（可切換版本）
# =========================
# 可選方法:
#   'smart' - 智能檢測（自動選擇最佳方法）⭐ 推薦
#   'hough_circles' - HoughCircles方法（testbygpt.py - 適合乾淨圖像）
#   'otsu_components' - Otsu+連通元件（b.py - 適合噪點多的圖像）⭐ 當前使用
#   'otsu_gauss' | 'adaptive' | 'anomaly' | 'otsu_gauss_enhanced' | 'otsu_gauss_anomaly'
DETECT_METHOD = os.getenv("DETECT_METHOD", "smart")

OUTPUT_SUBDIR_BY_METHOD = True
if OUTPUT_SUBDIR_BY_METHOD:
    OUTDIR = OUTDIR / f"det_{DETECT_METHOD}"

# =========================
# 3) 異常檢測參數
# =========================
ANOMALY_PARAMS = dict(
    bg_ksize=31,
    dog_enable=True,
    dog_sigma_small=1.2,
    dog_sigma_large=2.4,
    z_thresh=3.5,
    min_keep_area=20
)

# =========================
# 4) 背景校正與增強檢測參數
# =========================
BACKGROUND_CORRECTION_PARAMS = dict(
    # 背景估計參數
    bg_blur_ksize=101,           # 用於估計背景的高斯模糊核大小（必須是奇數，越大越能去除大範圍的背景變化）
    enable_contrast_stretch=True, # 是否啟用對比拉伸
    contrast_percentile_low=2,    # 對比拉伸的低百分位數
    contrast_percentile_high=98,  # 對比拉伸的高百分位數

    # 二值化參數
    otsu_blur_ksize=5,           # Otsu二值化前的高斯模糊核大小

    # 形態學運算參數
    morph_kernel_size=5,         # 形態學運算的核大小
    morph_open_iterations=1,     # 開運算迭代次數（去小雜點）
    morph_close_iterations=2,    # 閉運算迭代次數（填充孔洞輪廓）
)

# SimpleBlobDetector 參數
BLOB_DETECTOR_PARAMS = dict(
    # 顏色過濾
    filterByColor=True,          # 根據blob顏色過濾
    blobColor=255,               # 尋找白色blob（孔洞在二值化後是白的）

    # 面積過濾
    filterByArea=True,
    minArea=50,                  # 最小面積（像素）
    maxArea=10000,               # 最大面積（像素）

    # 圓度過濾
    filterByCircularity=True,
    minCircularity=0.7,          # 最小圓度（0-1，1為完美圓形）孔洞應該很圓

    # 凸度過濾
    filterByConvexity=True,
    minConvexity=0.8,            # 最小凸度

    # 慣性過濾
    filterByInertia=True,
    minInertiaRatio=0.5,         # 最小慣性比
)

# =========================
# 5) 異常孔洞檢測參數
# =========================
ANOMALY_HOLE_PARAMS = dict(
    # 圓度閾值（使用4πA/P²公式，範圍0-1，1為完美圓形）
    min_circularity=0.65,        # 低於此值判定為異常（變形、被污染的孔洞）

    # 面積閾值（相對於中位數面積的倍數）
    area_ratio_min=0.5,          # 面積小於中位數的50%視為異常
    area_ratio_max=1.8,          # 面積大於中位數的180%視為異常

    # 長寬比閾值
    max_aspect_ratio=1.5,        # bbox長寬比超過此值視為異常（太扁或太長）

    # 真圓度閾值（半徑變化）
    max_roundness_tir=5.0,       # TIR (Total Indicator Reading) 最大半徑變化（像素）
)

# =========================
# 6) HoughCircles 檢測參數（w.py參考 - 適合乾淨圖像的精確檢測）
# =========================
HOUGH_CIRCLES_PARAMS = dict(
    # Hough圓檢測參數（參考 w.py 的最佳參數）
    dp=1.2,                      # 累加器解析度與圖像解析度的反比（1.0-2.0，越小越精確但越慢）
    min_dist=70,                 # 圓心之間的最小距離（避免同一孔被多次檢測）
    min_radius=10,               # 最小圓半徑（像素）- 精確匹配孔洞大小
    max_radius=15,               # 最大圓半徑（像素）- 精確匹配孔洞大小
    canny_high=50,               # Canny邊緣檢測的高閾值（低閾值自動=高閾值/2）
    acc_thresh=18,               # Hough累加器閾值（越大越嚴格，只接受更"圓"的形狀）

    # 預處理參數（參考 w.py）
    gaussian_ksize=5,            # 高斯模糊核大小（必須是奇數）- 穩定邊緣但不抹掉內圈
    gaussian_sigma=1.5,          # 高斯模糊標準差 - 輕微模糊
)

# =========================
# 7) Otsu+連通元件檢測參數（b.py參考 - 專門處理高噪點圖像如 t_6）
# =========================
OTSU_COMPONENTS_PARAMS = dict(
    # 連通元件過濾參數（參考 b.py 針對 t_6 調校的數值）
    min_area=80,                 # 最小面積（像素）- 太小的白點視為雜訊
    max_area=600,                # 最大面積（像素）- 太大的區塊視為污漬
    min_circularity=0.65,        # 最小圓度（0-1，越接近1越圓）- 過濾不規則形狀

    # Bounding box 檢查（確保是正方形）
    max_aspect_diff=0.4,         # 長寬差異容忍度（0.4 = 40%）- bounding box 要差不多是正方形

    # 預處理參數（參考 b.py）
    gaussian_ksize=5,            # 高斯模糊核大小 - 降噪
    gaussian_sigma=1.5,          # 高斯模糊標準差

    # 二值化方式（針對灰色背景 + 黑色圓洞）
    use_binary_inv=True,         # 使用反向二值化（黑洞->白，背景->黑）- Otsu反向二值化
)

# =========================
# 智能檢測模式配置（參考 t.py 的自動判斷邏輯）
# =========================
SMART_DETECTION_PARAMS = dict(
    # 自動選擇方法的閾值（基於實際測試結果優化）
    noise_threshold=700,         # 噪點強度閾值（Laplacian方差）- 700可區分 t_6(987) 與其他圖像(617)
    brightness_variance_threshold=1500,  # 亮度方差閾值（暫未使用）
    brightness_threshold=80,     # 亮度閾值（參考 t.py）- 低於此值判定為黑底亮點圖

    # 方法優先級（當無法自動判斷時）
    default_method="hough_circles",  # 'hough_circles' | 'otsu_components'

    # 是否啟用自動選擇
    enable_auto_select=True,     # True: 自動選擇，False: 使用default_method

    # 閾值說明（基於實際測試結果）:
    # - t_6.png (高噪點圖):  noise=987, mean=93.7  → otsu_components (專門處理噪點+亮環)
    # - s_1.png (乾淨圖):    noise=616, mean=204.0 → hough_circles (精確圓形檢測)
    # - t_1.png (中等噪點):  noise=617, mean=205.3 → hough_circles (標準檢測)
    # - t_7.png (黑底亮點):  mean<80               → hough_circles (反轉後檢測)
    #
    # 決策規則:
    # 1. 極高噪點 (noise > 900) → otsu_components
    # 2. 高噪點 (noise > 700)   → otsu_components
    # 3. 黑底亮點 (mean < 50)   → hough_circles (適合反轉檢測)
    # 4. 其他標準圖像           → hough_circles (默認)
)