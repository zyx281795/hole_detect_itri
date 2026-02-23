# 孔洞檢測系統 - 完整使用指南

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.0+-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

這是一個功能完整的模組化孔洞檢測系統，提供多種檢測算法、圓形擬合方法、異常檢測和自動化量測功能。

---

## 📋 目錄

- [系統概述](#系統概述)
- [快速開始](#快速開始)
- [核心功能](#核心功能)
- [檔案結構](#檔案結構)
- [檢測方法詳解](#檢測方法詳解)
- [圓形擬合算法](#圓形擬合算法)
- [完整執行流程](#完整執行流程)
- [配置參數](#配置參數)
- [輸出文件說明](#輸出文件說明)
- [使用範例](#使用範例)
- [進階功能](#進階功能)
- [故障排除](#故障排除)
- [性能對比](#性能對比)

---

## 系統概述

### 主要特點

- ✅ **8 種檢測方法**：從簡單的 Otsu 到智能自適應選擇
- ✅ **4 種圓形擬合算法**：最小外接圓、最小二乘法、最優擬合、Hough 變換
- ✅ **智能異常檢測**：自動識別變形、污染、不完整的孔洞
- ✅ **自動化量測**：從像素到實際尺寸的完整換算鏈
- ✅ **批次處理**：支援單張或批次圖像處理
- ✅ **靈活配置**：所有參數集中管理，易於調整
- ✅ **詳細輸出**：CSV 數據、可視化圖像、參數說明文檔

### 適用場景

- 工業零件孔洞檢測與量測
- 圓形目標自動識別
- 質量控制與異常檢測
- 精密測量與真圓度分析

---

## 快速開始

### 安裝依賴

```bash
pip install -r requirements.txt
```

**必要套件：**
- `opencv-python` >= 4.0
- `numpy`
- `pandas`
- `scipy`
- `scikit-learn`

### 基本使用

```bash
# 使用默認配置（智能檢測模式）
python run.py

# 指定單一擬合方法
python run.py --method optimal

# 使用所有擬合方法進行比較
python run.py --all-methods
```

### 切換檢測方法

```bash
# 使用 HoughCircles 方法（適合規則圓孔）
DETECT_METHOD=hough_circles python run.py

# 使用增強版檢測（適合背景不均勻）
DETECT_METHOD=otsu_gauss_enhanced python run.py

# 使用智能模式（自動選擇最佳方法）⭐ 推薦
DETECT_METHOD=smart python run.py
```

---

## 核心功能

### 1. 多種檢測方法

| 方法 | 適用場景 | 特點 |
|------|---------|------|
| **smart** ⭐ | 未知圖像質量 | 自動分析圖像特徵，選擇最佳方法 |
| **hough_circles** | 規則圓形孔洞 | 直接檢測圓形，抗雜質能力強 |
| **otsu_gauss** | 均勻光照 | 簡單快速，基礎方法 |
| **otsu_gauss_enhanced** | 不均勻光照 | 背景校正 + SimpleBlobDetector |
| **otsu_components** | 高噪聲圖像 | 連通元件分析，適合 t_6 類型 |
| **adaptive** | 局部亮度變化 | 自適應閾值 |
| **anomaly** | 異常檢測優先 | Robust Z-score + DoG |
| **otsu_gauss_anomaly** | 需要異常分類 | 保留所有候選並統計分類 |

### 2. 圓形擬合算法

- **min_enclosing**：最小外接圓（快速、保守）
- **least_squares**：最小二乘法（精確、數學最優）
- **optimal**：幾何中心擬合（簡單、快速估算）
- **hough**：Hough 變換（抗遮擋、部分輪廓）

### 3. 異常檢測

**多維度判定標準：**
- 圓度 (Circularity): 4πA/P²
- 面積比 (Area Ratio): 相對中位數面積
- 長寬比 (Aspect Ratio): bbox 長寬比例
- 真圓度 (TIR): 輪廓半徑變化量

### 4. 自動化量測

- 網格自動排列（左→右、上→下）
- 像素到實際尺寸自動換算
- 真圓度多指標計算（4π、RMS、TIR）
- CSV 標籤自動對應

---

## 檔案結構

```
detect/
├── config.py                      # 配置文件（所有參數集中管理）⭐
├── __init__.py                    # 模組初始化
├── run.py                         # 主執行腳本（CLI 入口）⭐
├── main.py                        # 模組化主程式
│
├── image_io.py                    # 圖像讀取與預處理
├── detection_methods.py           # 8 種檢測方法實現
├── circle_analysis.py             # 圓形擬合與統計分析
├── visualization.py               # 可視化與標註
├── grid_layout.py                 # 網格排列與 CSV 導出
│
├── example_anomaly_detection.py   # 異常檢測使用範例
├── requirements.txt               # 依賴套件清單
│
├── README.md                      # 基本說明
├── README_FINAL.md                # 完整使用指南（本文件）⭐
├── MULTI_METHODS_README.md        # 多擬合方法說明
├── ENHANCED_DETECTION_README.md   # 增強版檢測詳解
├── ANOMALY_DETECTION_GUIDE.md     # 異常檢測完整指南
├── HOUGH_CIRCLES_GUIDE.md         # HoughCircles 使用指南
├── INTEGRATION_SUMMARY.md         # 整合總結
├── PROCESS_FLOW.md                # 流程總覽
│
└── test/                          # 測試文件與樣本
    ├── s_1.png, s_3.png          # 乾淨樣本
    ├── t_*.png                   # 有雜質樣本
    ├── test_smart_detection.py   # 智能檢測測試
    └── output/                   # 測試輸出結果
```

---

## 檢測方法詳解

### 1. 智能檢測模式 (smart) ⭐ 推薦

**工作原理：**
1. 分析圖像特徵（Laplacian 噪聲、亮度方差）
2. 自動選擇最佳檢測方法
3. 返回檢測結果和選擇理由

**使用場景：**
- 圖像質量未知
- 需要自動化處理
- 批次處理不同來源的圖像

**配置參數 (config.py):**
```python
SMART_DETECTION_PARAMS = dict(
    noise_threshold=700,              # 噪點強度閾值
    brightness_variance_threshold=1500,  # 亮度方差閾值
    default_method="hough_circles",   # 默認方法
    enable_auto_select=True,          # 啟用自動選擇
)
```

### 2. HoughCircles 方法 (hough_circles)

**優勢：**
- ✅ 直接檢測圓形，不需要二值化
- ✅ 專門檢測內圈黑色圓孔
- ✅ 對光照不均勻和雜質有較好抵抗力
- ✅ 參數可調，適應不同尺寸孔洞

**關鍵參數：**
```python
HOUGH_CIRCLES_PARAMS = dict(
    min_radius=10,        # 最小半徑 ⭐ 根據實際孔洞調整
    max_radius=15,        # 最大半徑 ⭐
    min_dist=70,          # 圓心最小距離
    acc_thresh=18,        # 累加器閾值（越大越嚴格）
    canny_high=50,        # Canny 邊緣閾值
)
```

**調整建議：**
- 檢測不到 → 降低 `acc_thresh`，擴大半徑範圍
- 誤報太多 → 提高 `acc_thresh`，縮小半徑範圍

### 3. 增強版檢測 (otsu_gauss_enhanced)

**工作流程：**
```
原始圖像
  ↓ 背景校正（大高斯模糊估計背景）
  ↓ 對比拉伸（可選）
  ↓ Otsu 二值化
  ↓ 形態學運算（開/閉運算）
  ↓ SimpleBlobDetector 圓形檢測
  ↓ 結果
```

**適用場景：**
- 背景光照不均勻
- 需要嚴格的圓形過濾
- 圖像有漸變或污漬

**關鍵參數：**
```python
BACKGROUND_CORRECTION_PARAMS = dict(
    bg_blur_ksize=101,            # 背景估計核大小
    enable_contrast_stretch=True, # 啟用對比拉伸
)

BLOB_DETECTOR_PARAMS = dict(
    minCircularity=0.7,   # 最小圓度
    minArea=50,           # 最小面積
    maxArea=10000,        # 最大面積
)
```

### 4. Otsu + 連通元件 (otsu_components)

**特點：**
- 適合高噪聲、有亮環的圖像（如 t_6.png）
- 使用連通元件分析替代輪廓檢測
- 多重過濾：面積、圓度、長寬比

**配置：**
```python
OTSU_COMPONENTS_PARAMS = dict(
    min_area=80,          # 最小面積
    max_area=600,         # 最大面積
    min_circularity=0.65, # 最小圓度
    max_aspect_diff=0.4,  # 長寬差異容忍度
)
```

### 5. 異常檢測模式 (otsu_gauss_anomaly)

**特性：**
- 保留所有候選孔洞（不在檢測階段過濾）
- 使用統計方法自動分類正常/異常
- 返回異常詳情和原因

**使用範例：**
```bash
python example_anomaly_detection.py test/s_1.png
```

**輸出示例：**
```
正常孔洞: 25
異常孔洞: 1
  孔洞#0: 面積=177.5px², 圓度=0.6733, 原因: 圓度不足; 面積過小
```

---

## 圓形擬合算法

### 對比表

| 算法 | 速度 | 精度 | 特點 | 適用場景 |
|------|-----|------|------|---------|
| **min_enclosing** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | 保證完全包圍 | 保守估計、快速檢測 |
| **least_squares** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 數學最優 | 精密測量、低噪聲 |
| **optimal** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | 幾何中心 | 快速估算 |
| **hough** | ⭐⭐⭐ | ⭐⭐⭐⭐ | 抗遮擋 | 部分輪廓、缺損孔洞 |

### 使用方式

```bash
# 單一方法
python run.py --method least_squares

# 所有方法比較
python run.py --all-methods
```

**多方法比較輸出：**
- `{stem}_comparison.png` - 所有方法疊加圖（顏色編碼）
- `{stem}_all_methods.csv` - 綜合比較數據
- 各方法單獨的圖像和 CSV

**顏色編碼：**
- 🟡 黃色 - min_enclosing
- 🔵 青色 - least_squares
- 🟣 洋紅色 - optimal
- 🔴 藍色 - hough

---

## 完整執行流程

```
┌─────────────────────────────────────────┐
│ 1. 啟動與配置 (run.py)                  │
│    ├─ 解析命令行參數                     │
│    ├─ 讀取 config.py 配置               │
│    └─ 載入 CSV 測量標籤                 │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│ 2. 圖像讀取 (image_io.py)               │
│    └─ read_gray(): 轉換為灰階            │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│ 3. 孔洞檢測 (detection_methods.py)      │
│    ├─ auto_polarity() 選擇檢測方法      │
│    │   ├─ smart: 智能選擇                │
│    │   ├─ hough_circles: 圓形檢測       │
│    │   ├─ otsu_gauss_enhanced: 增強版   │
│    │   └─ 其他方法...                    │
│    └─ 返回: mask, contours, polarity     │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│ 4. 圓形擬合與統計 (circle_analysis.py)  │
│    ├─ filter_and_stats()                │
│    │   ├─ 過濾噪點（面積、圓度）         │
│    │   ├─ 選擇擬合方法                   │
│    │   └─ 計算真圓度指標                 │
│    └─ 可選: classify_holes() 異常分類   │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│ 5. 網格排列 (grid_layout.py)            │
│    ├─ assign_grid() 分配網格位置        │
│    └─ order_indices_lr_then_tb() 排序   │
│        (左→右, 上→下)                    │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│ 6. 可視化標註 (visualization.py)        │
│    ├─ annotate_and_compute()            │
│    │   ├─ 第一行: CSV 實測值             │
│    │   ├─ 第二行: x = 像素直徑           │
│    │   └─ 第三行: y' = 實際長度          │
│    └─ draw_overlay() 輪廓疊加圖          │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│ 7. 結果輸出                              │
│    ├─ 圖像輸出                           │
│    │   ├─ {stem}_mask.png               │
│    │   ├─ {stem}_overlay.png            │
│    │   └─ {stem}_{method}.png           │
│    ├─ CSV 輸出                           │
│    │   └─ {stem}_{method}_results.csv   │
│    └─ 文檔輸出                           │
│        └─ csv_schema.json               │
└─────────────────────────────────────────┘
```

---

## 配置參數

### 核心配置 (config.py)

#### 1. 基本路徑設定

```python
# 輸入圖像路徑
IMAGE_PATH = Path(r"your_image.tif")

# 輸出目錄
OUTDIR = Path(r"output_folder")

# 批次處理（可選）
BATCH_DIR = Path(r"batch_folder")  # 設為 None 禁用批次
BATCH_GLOB = "*.tif"                # 批次文件匹配模式

# CSV 測量標籤路徑
CSV_MEAS_PATH = Path(r"measurements.csv")
```

#### 2. 檢測方法選擇

```python
# 可選方法:
# 'smart'                    - 智能選擇 ⭐ 推薦
# 'hough_circles'           - HoughCircles（適合規則圓孔）#
# 'otsu_components'         - Otsu+連通元件（適合噪點多）#
# 'otsu_gauss_enhanced'     - 增強版（背景校正）#
# 'otsu_gauss_anomaly'      - 增強版+異常檢測

DETECT_METHOD = "smart"
```

#### 3. 網格與視覺化

```python
GRID_ROWS = None    # None = 自動推斷
GRID_COLS = None

FONT_SCALE = 0.6    # 標註字體大小
THICKNESS = 2       # 線條粗細
```

### 各方法專用參數

#### HoughCircles 參數

```python
HOUGH_CIRCLES_PARAMS = dict(
    dp=1.2,              # 累加器解析度（1.0-2.0）
    min_dist=70,         # 圓心最小距離
    min_radius=10,       # 最小半徑 ⭐
    max_radius=15,       # 最大半徑 ⭐
    canny_high=50,       # Canny 邊緣閾值
    acc_thresh=18,       # 累加器閾值（越大越嚴格）
    gaussian_ksize=5,    # 高斯模糊核
    gaussian_sigma=1.5,  # 高斯標準差
)
```

#### 背景校正參數

```python
BACKGROUND_CORRECTION_PARAMS = dict(
    bg_blur_ksize=101,             # 背景估計核大小（奇數）
    enable_contrast_stretch=True,   # 啟用對比拉伸
    contrast_percentile_low=2,      # 對比拉伸低百分位
    contrast_percentile_high=98,    # 對比拉伸高百分位
    otsu_blur_ksize=5,             # Otsu 前模糊核
    morph_kernel_size=5,           # 形態學核大小
    morph_open_iterations=1,       # 開運算次數
    morph_close_iterations=2,      # 閉運算次數
)
```

#### SimpleBlobDetector 參數

```python
BLOB_DETECTOR_PARAMS = dict(
    filterByColor=True,
    blobColor=255,          # 尋找白色 blob
    filterByArea=True,
    minArea=50,            # 最小面積
    maxArea=10000,         # 最大面積
    filterByCircularity=True,
    minCircularity=0.7,    # 最小圓度 ⭐
    filterByConvexity=True,
    minConvexity=0.8,      # 最小凸度
    filterByInertia=True,
    minInertiaRatio=0.5,   # 最小慣性比
)
```

#### 異常孔洞檢測參數

```python
ANOMALY_HOLE_PARAMS = dict(
    min_circularity=0.65,      # 圓度閾值
    area_ratio_min=0.5,        # 面積下限（相對中位數）
    area_ratio_max=1.8,        # 面積上限（相對中位數）
    max_aspect_ratio=1.5,      # 長寬比上限
    max_roundness_tir=5.0,     # TIR 真圓度上限（像素）
)
```

#### 智能檢測參數

```python
SMART_DETECTION_PARAMS = dict(
    noise_threshold=700,               # 噪點強度閾值
    brightness_variance_threshold=1500,  # 亮度方差閾值
    default_method="hough_circles",    # 默認方法
    enable_auto_select=True,           # 啟用自動選擇
)
```

---

## 輸出文件說明

### 單一方法模式

運行 `python run.py --method optimal` 會產生：

```
output_folder/det_smart/
├── image_name_mask.png                 # 二值化遮罩
├── image_name_overlay.png              # 輪廓疊加圖
├── image_name_optimal.png              # 標註結果圖
├── image_name_optimal_results.csv      # 詳細數據
└── csv_schema.json                     # CSV 變數說明
```

### 多方法比較模式

運行 `python run.py --all-methods` 會產生：

```
output_folder/det_smart/
├── image_name_mask.png                 # 通用遮罩
├── image_name_overlay.png              # 通用疊加圖
│
├── image_name_min_enclosing.png        # 各方法結果圖
├── image_name_least_squares.png
├── image_name_optimal.png
├── image_name_hough.png
│
├── image_name_min_enclosing_results.csv   # 各方法數據
├── image_name_least_squares_results.csv
├── image_name_optimal_results.csv
├── image_name_hough_results.csv
│
├── image_name_comparison.png           # 所有方法疊加比較圖 ⭐
├── image_name_all_methods.csv          # 綜合比較數據 ⭐
└── csv_schema.json
```

### CSV 數據格式

#### 單一方法 CSV 欄位

| 欄位 | 說明 |
|------|------|
| `id` | 孔洞編號 |
| `row`, `col` | 網格行列位置 |
| `cx`, `cy` | 輪廓幾何中心 |
| `fit_cx`, `fit_cy`, `fit_r` | 擬合圓參數 |
| `roundness_4pi` | 4π 真圓度 |
| `roundness_rms` | RMS 真圓度 |
| `roundness_tir` | TIR 真圓度（半徑變化） |
| `real_diameter` | 擬合圓直徑（真圓直徑） |
| `diameter_px` | 像素直徑（整數） |
| `yprime` | 換算後實際長度 |
| `yprime_unit` | 長度單位 |
| `a` | 像素到實際長度的比例係數 |
| `csv_label` | 對應的 CSV 標籤 |
| `fit_method` | 使用的擬合方法 |

#### 多方法比較 CSV 欄位

包含以上欄位，另外增加：
- `method` - 擬合方法名稱
- `r_max`, `r_min`, `r_mean` - 半徑統計

### csv_schema.json 說明

自動生成的變數解釋文檔，包含所有欄位的詳細說明和用途。

---

## 使用範例

### 範例 1: 基本檢測

```bash
# 1. 編輯 config.py 設定圖像路徑
# IMAGE_PATH = Path(r"D:\images\sample.tif")

# 2. 運行檢測
python run.py

# 3. 查看結果
# 輸出位於: OUTDIR/det_smart/
```

### 範例 2: 批次處理

```python
# config.py
BATCH_DIR = Path(r"D:\images\batch")
BATCH_GLOB = "*.tif"
```

```bash
python run.py --all-methods
```

### 範例 3: 異常檢測

```bash
# 使用異常檢測示例腳本
python example_anomaly_detection.py test/s_1.png output.png

# 或在 config.py 設定
# DETECT_METHOD = "otsu_gauss_anomaly"
python run.py
```

### 範例 4: 在 Python 中使用

```python
from image_io import read_gray
from detection_methods import auto_polarity
from circle_analysis import filter_and_stats, classify_holes
from visualization import draw_overlay
import cv2

# 讀取圖像
gray = read_gray("image.tif")

# 檢測孔洞
mask, contours, polarity = auto_polarity(gray, method="smart")

# 過濾和統計
filtered, stats = filter_and_stats(contours, fit_method="optimal")

# 異常分類（可選）
classification = classify_holes(filtered, stats)
print(f"正常: {len(classification['normal_indices'])}")
print(f"異常: {len(classification['anomaly_indices'])}")

# 可視化
overlay = draw_overlay(gray, filtered)
cv2.imwrite("result.png", overlay)
```

### 範例 5: 方法對比

```python
from detection_methods import (
    detect_hough_circles,
    detect_otsu_gauss_enhanced,
    detect_otsu_components
)

# 測試三種方法
methods = {
    "HoughCircles": detect_hough_circles,
    "Enhanced": detect_otsu_gauss_enhanced,
    "Components": detect_otsu_components,
}

for name, method in methods.items():
    mask, contours, _ = method(gray)
    print(f"{name}: 檢測到 {len(contours)} 個候選孔洞")
```

---

## 進階功能

### 1. 自定義檢測方法

```python
# detection_methods.py

def my_custom_detection(gray: np.ndarray):
    """自定義檢測方法"""
    # 實現你的檢測邏輯
    # ...

    return mask, contours, polarity

# 在 auto_polarity() 中註冊
def auto_polarity(gray, method="otsu_gauss"):
    if method == "my_custom":
        return my_custom_detection(gray)
    # ...
```

### 2. 自定義擬合方法

```python
# circle_analysis.py

def fit_circle_my_method(contour):
    """自定義擬合方法"""
    # 實現擬合算法
    # ...

    return fit_cx, fit_cy, fit_r

# 在 contour_stats() 中註冊
fit_functions = {
    "min_enclosing": fit_circle_min_enclosing,
    "my_method": fit_circle_my_method,  # 新增
}
```

### 3. 自定義異常判定

```python
# config.py

ANOMALY_HOLE_PARAMS = dict(
    min_circularity=0.70,      # 自定義閾值
    area_ratio_min=0.4,        # 更寬鬆的範圍
    area_ratio_max=2.0,
    max_aspect_ratio=1.8,
    max_roundness_tir=8.0,
)
```

### 4. 整合到自己的項目

```python
import sys
sys.path.append('path/to/detect')

from detect import (
    read_gray,
    auto_polarity,
    filter_and_stats,
    annotate_and_compute,
    save_csv
)

# 使用檢測系統
def process_image(image_path, output_path):
    gray = read_gray(image_path)
    mask, contours, _ = auto_polarity(gray, method="smart")
    filtered, stats = filter_and_stats(contours)

    # 自定義後續處理
    # ...

    return stats
```

---

## 故障排除

### 問題 1: 檢測不到孔洞

**可能原因與解決方案：**

1. **半徑範圍不對** (HoughCircles)
   ```python
   # config.py
   HOUGH_CIRCLES_PARAMS = dict(
       min_radius=8,   # 降低最小值
       max_radius=20,  # 提高最大值
   )
   ```

2. **閾值過於嚴格**
   ```python
   # 降低累加器閾值
   acc_thresh=15,  # 從 18 降到 15

   # 或降低圓度要求
   minCircularity=0.6,  # 從 0.7 降到 0.6
   ```

3. **檢測方法不適合**
   ```bash
   # 切換到智能模式
   DETECT_METHOD=smart python run.py
   ```

### 問題 2: 誤報太多

**解決方案：**

1. **提高檢測嚴格度**
   ```python
   HOUGH_CIRCLES_PARAMS = dict(
       acc_thresh=22,  # 提高閾值
   )

   BLOB_DETECTOR_PARAMS = dict(
       minCircularity=0.8,  # 提高圓度要求
   )
   ```

2. **縮小半徑範圍**
   ```python
   min_radius=11,
   max_radius=14,  # 更精確的範圍
   ```

### 問題 3: 背景不均勻影響檢測

**解決方案：**

```python
# 使用增強版檢測
DETECT_METHOD = "otsu_gauss_enhanced"

# 調整背景校正參數
BACKGROUND_CORRECTION_PARAMS = dict(
    bg_blur_ksize=151,  # 增大核大小
    enable_contrast_stretch=True,
)
```

### 問題 4: 太多孔洞被標記為異常

**解決方案：**

```python
# 放寬異常檢測閾值
ANOMALY_HOLE_PARAMS = dict(
    min_circularity=0.60,      # 降低（從 0.65）
    area_ratio_min=0.4,        # 擴大範圍
    area_ratio_max=2.0,
    max_aspect_ratio=2.0,      # 提高容忍度
)
```

### 問題 5: 導入錯誤

```bash
# 確保安裝所有依賴
pip install opencv-python numpy pandas scipy scikit-learn

# 檢查 Python 版本
python --version  # 需要 >= 3.9
```

### 問題 6: CSV 數據對不上

**檢查：**
1. CSV 標籤文件格式是否正確
2. 網格行列數設定是否正確
3. 孔洞數量是否與 CSV 行數匹配

```python
# 自動推斷網格（推薦）
GRID_ROWS = None
GRID_COLS = None

# 或手動設定
GRID_ROWS = 5
GRID_COLS = 5
```

---

## 性能對比

### 檢測方法對比

基於測試數據（s_1.png: 乾淨樣本, t_6.png: 高噪聲樣本）：

| 方法 | s_1.png | t_6.png | 速度 | 推薦場景 |
|------|---------|---------|------|---------|
| **smart** | ✅ 25/25 | ✅ 25/25 | ⭐⭐⭐⭐ | 通用 ⭐ |
| **hough_circles** | ✅ 25/25 | ✅ 25/25 | ⭐⭐⭐⭐⭐ | 規則圓孔 |
| **otsu_gauss** | ✅ 25/26 | ❌ 低準確 | ⭐⭐⭐⭐⭐ | 簡單背景 |
| **otsu_gauss_enhanced** | ✅ 25/25 | ⭐ 22/25 | ⭐⭐⭐ | 複雜背景 |
| **otsu_components** | ✅ 25/25 | ✅ 25/25 | ⭐⭐⭐⭐ | 高噪聲 |

### 擬合方法對比

| 算法 | 計算時間 | 精度 | 穩定性 | 推薦用途 |
|------|---------|------|--------|---------|
| **min_enclosing** | 0.5ms | 中 | 高 | 快速檢測 |
| **least_squares** | 5-10ms | 高 | 中 | 精密測量 |
| **optimal** | 0.3ms | 低 | 高 | 快速估算 |
| **hough** | 3-5ms | 中高 | 中 | 缺損輪廓 |

---

## 相關文檔

- **README.md** - 基本介紹
- **MULTI_METHODS_README.md** - 多擬合方法詳解
- **ENHANCED_DETECTION_README.md** - 增強版檢測完整說明
- **ANOMALY_DETECTION_GUIDE.md** - 異常檢測完整指南
- **HOUGH_CIRCLES_GUIDE.md** - HoughCircles 使用詳解
- **INTEGRATION_SUMMARY.md** - 功能整合總結
- **PROCESS_FLOW.md** - 完整流程總覽

---

## 常見應用場景

### 場景 1: 工業零件質檢

```python
# 批次處理，異常檢測，輸出報告
DETECT_METHOD = "smart"
BATCH_DIR = Path("quality_check_images")

python run.py --all-methods
# 檢查 CSV 中的真圓度和異常標記
```

### 場景 2: 精密測量

```python
# 使用最小二乘法，高精度擬合
python run.py --method least_squares

# 分析 CSV 中的 fit_r, roundness_tir
```

### 場景 3: 自動化產線

```python
from detect import auto_polarity, filter_and_stats

def quality_check(image):
    gray = read_gray(image)
    mask, contours, _ = auto_polarity(gray, "smart")
    filtered, stats = filter_and_stats(contours)

    # 檢查真圓度
    for s in stats:
        if s["roundness_tir"] > 5.0:
            return "FAIL"

    return "PASS"
```

---

## 版本歷史

### v2.0 (2025-12-02) - 當前版本 ⭐

- ✅ 新增智能檢測模式（自動選擇最佳方法）
- ✅ 整合 HoughCircles 方法
- ✅ 新增 Otsu + 連通元件方法
- ✅ 完整的異常檢測功能
- ✅ 支援 4 種圓形擬合算法
- ✅ 自動生成 CSV schema 文檔
- ✅ 完整的文檔系統

### v1.0 - 原始版本

- ✓ 基礎 Otsu + Gaussian 檢測
- ✓ 最小外接圓擬合
- ✓ CSV 輸出
- ✓ 網格排列

---

## 授權與貢獻

本項目採用 MIT 授權。

**貢獻者：**
- 核心系統開發
- HoughCircles 方法整合
- 異常檢測功能
- 智能選擇機制

---

## 技術支持

如有問題或建議：

1. 查閱相關文檔（見上方「相關文檔」章節）
2. 檢查 `config.py` 配置
3. 運行測試腳本 `test/test_smart_detection.py`
4. 查看測試輸出 `test/output/`

---

## 總結

這是一個功能完整、高度模組化的孔洞檢測系統：

✅ **8 種檢測方法** - 適應各種圖像質量
✅ **4 種擬合算法** - 滿足不同精度需求
✅ **智能自動選擇** - 簡化使用流程
✅ **異常檢測** - 質量控制保證
✅ **完整測量鏈** - 從像素到實際尺寸
✅ **靈活配置** - 所有參數可調
✅ **詳細輸出** - CSV + 圖像 + 文檔

**立即開始使用：**

```bash
python run.py
```

**Happy Detecting! 🎯**
