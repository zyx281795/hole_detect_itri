# 增強版孔洞檢測使用說明

本文檔說明如何使用新增的背景校正和異常孔洞檢測功能。

## 新功能概述

### 1. 背景校正 (Background Correction)
- 使用大的高斯模糊估計背景亮度
- 從原圖中減去背景，凸顯孔洞和污點
- 有效處理不均勻光照和漸變背景

### 2. 對比拉伸 (Contrast Stretching)
- 將圖像亮度範圍拉伸到0-255
- 增強孔洞與背景的對比度
- 可選功能，可在config.py中啟用/禁用

### 3. SimpleBlobDetector 圓形特徵檢測
- 專門針對圓形blob的檢測器
- 可設定圓度、凸度、慣性比等過濾條件
- 自動排除不規則形狀的雜質

### 4. 異常孔洞檢測
- 基於多種指標判斷孔洞是否異常：
  - **圓度 (Circularity)**: 使用4πA/P²公式
  - **面積 (Area)**: 相對於中位數的倍數
  - **長寬比 (Aspect Ratio)**: bbox的長寬比
  - **真圓度 (Roundness TIR)**: 半徑變化量

## 使用方法

### 方法1: 使用增強版檢測（推薦）

在 `config.py` 中設定檢測方法：

```python
DETECT_METHOD = "otsu_gauss_enhanced"
```

### 方法2: 在代碼中直接調用

```python
from detect import detect_otsu_gauss_enhanced, classify_holes, filter_and_stats
import cv2

# 讀取圖像
gray = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)

# 使用增強版檢測
mask, contours, polarity = detect_otsu_gauss_enhanced(gray)

# 計算統計資訊
filtered_contours, stats = filter_and_stats(contours)

# 分類正常和異常孔洞
classification = classify_holes(filtered_contours, stats)

print(f"正常孔洞: {len(classification['normal_indices'])}")
print(f"異常孔洞: {len(classification['anomaly_indices'])}")

# 查看異常孔洞詳情
for anomaly in classification['anomaly_details']:
    print(f"孔洞 #{anomaly['index']}: {anomaly['reasons']}")
```

## 配置參數說明

### config.py 中的參數配置

#### 1. 背景校正參數 (BACKGROUND_CORRECTION_PARAMS)

```python
BACKGROUND_CORRECTION_PARAMS = dict(
    # 背景估計參數
    bg_blur_ksize=101,           # 高斯模糊核大小（必須是奇數）
                                 # 越大越能去除大範圍的背景變化
                                 # 建議值：51-151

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
```

**參數調整建議：**
- `bg_blur_ksize`: 如果背景變化範圍很大，增加此值（如151）；如果背景比較均勻，可以減小（如51）
- `enable_contrast_stretch`: 如果圖像對比度很低，建議啟用
- `morph_open_iterations`: 如果有很多小雜點，可以增加到2-3
- `morph_close_iterations`: 如果孔洞輪廓不完整，可以增加到3-4

#### 2. SimpleBlobDetector 參數 (BLOB_DETECTOR_PARAMS)

```python
BLOB_DETECTOR_PARAMS = dict(
    # 顏色過濾
    filterByColor=True,          # 根據blob顏色過濾
    blobColor=255,               # 尋找白色blob（255）或黑色blob（0）

    # 面積過濾
    filterByArea=True,
    minArea=50,                  # 最小面積（像素）
    maxArea=10000,               # 最大面積（像素）

    # 圓度過濾
    filterByCircularity=True,
    minCircularity=0.7,          # 最小圓度（0-1，1為完美圓形）
                                 # 孔洞應該很圓，雜質通常比較不圓

    # 凸度過濾
    filterByConvexity=True,
    minConvexity=0.8,            # 最小凸度（0-1）

    # 慣性過濾
    filterByInertia=True,
    minInertiaRatio=0.5,         # 最小慣性比（0-1）
)
```

**參數調整建議：**
- `minCircularity`: 如果孔洞形狀不太規則，可以降低到0.6；如果要嚴格篩選，可以提高到0.8
- `minArea/maxArea`: 根據實際孔洞大小調整
- `blobColor`: 取決於二值化後孔洞是白色（255）還是黑色（0）

#### 3. 異常孔洞檢測參數 (ANOMALY_HOLE_PARAMS)

```python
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
```

**參數調整建議：**
- `min_circularity`: 根據孔洞的理想圓度設定，越嚴格設定越高
- `area_ratio_min/max`: 如果孔洞大小變化大，可以放寬範圍（如0.3-2.0）
- `max_aspect_ratio`: 理想圓形應該接近1，可以根據實際情況調整容忍度
- `max_roundness_tir`: 半徑變化的容許值，單位是像素

## 完整使用示例

```python
import cv2
from detect import (
    read_gray,
    detect_otsu_gauss_enhanced,
    filter_and_stats,
    classify_holes,
    draw_overlay
)

# 1. 讀取圖像
image_path = "path/to/your/image.tif"
gray = read_gray(image_path)

# 2. 使用增強版檢測
print("正在進行背景校正和孔洞檢測...")
mask, contours, polarity = detect_otsu_gauss_enhanced(gray)
print(f"檢測到 {len(contours)} 個候選孔洞")

# 3. 過濾和統計
filtered, stats = filter_and_stats(contours)
print(f"過濾後保留 {len(filtered)} 個孔洞")

# 4. 分類異常孔洞
classification = classify_holes(filtered, stats)
normal_count = len(classification['normal_indices'])
anomaly_count = len(classification['anomaly_indices'])

print(f"\n=== 分類結果 ===")
print(f"正常孔洞: {normal_count}")
print(f"異常孔洞: {anomaly_count}")

# 5. 顯示異常孔洞詳情
if anomaly_count > 0:
    print(f"\n=== 異常孔洞詳情 ===")
    for anomaly in classification['anomaly_details']:
        idx = anomaly['index']
        reasons = ', '.join(anomaly['reasons'])
        circ = anomaly.get('circularity', 0)
        print(f"孔洞 #{idx}: 圓度={circ:.3f}, 原因: {reasons}")

# 6. 視覺化結果
overlay = draw_overlay(gray, filtered)

# 在異常孔洞上標註紅色
for idx in classification['anomaly_indices']:
    contour = filtered[idx]
    cv2.drawContours(overlay, [contour], -1, (0, 0, 255), 2)  # 紅色

# 在正常孔洞上標註綠色
for idx in classification['normal_indices']:
    contour = filtered[idx]
    cv2.drawContours(overlay, [contour], -1, (0, 255, 0), 2)  # 綠色

# 7. 保存結果
cv2.imwrite("output_mask.png", mask)
cv2.imwrite("output_overlay.png", overlay)
print("\n結果已保存！")
```

## 工作流程

增強版檢測的完整流程：

```
原始圖像
    ↓
[步驟1] 背景校正 (background_correction)
    → 使用大的高斯模糊估計背景
    → 原圖 - 背景 = 凸顯孔洞
    ↓
[步驟2] 對比拉伸 (contrast_stretch) [可選]
    → 將亮度範圍拉伸到0-255
    ↓
[步驟3] 高斯模糊
    → 平滑圖像，減少噪聲
    ↓
[步驟4] Otsu二值化
    → 嘗試兩種極性（正常/反轉）
    ↓
[步驟5] 形態學運算 (morphology_clean)
    → 開運算：去除小雜點
    → 閉運算：讓孔洞輪廓更完整
    ↓
[步驟6] 孔洞檢測
    → 選項A: SimpleBlobDetector（推薦用於圓形）
    → 選項B: 傳統輪廓檢測
    ↓
[步驟7] 評估並選擇最佳極性
    → 基於圓度分數和孔洞數量
    ↓
最終結果：遮罩 + 輪廓列表
```

## 異常孔洞判定邏輯

```python
對於每個孔洞：
    計算 circularity = 4πA / P²
    計算 area_ratio = area / median_area
    計算 aspect_ratio = max(w,h) / min(w,h)
    計算 roundness_tir = r_max - r_min

    異常條件：
        IF circularity < min_circularity:
            → 判定為異常（形狀不圓）

        IF area_ratio < area_ratio_min OR area_ratio > area_ratio_max:
            → 判定為異常（面積異常）

        IF aspect_ratio > max_aspect_ratio:
            → 判定為異常（長寬比異常，太扁或太長）

        IF roundness_tir > max_roundness_tir:
            → 判定為異常（真圓度超標，輪廓不平滑）
```

## 常見問題與調整

### Q1: 背景校正後孔洞變得不明顯怎麼辦？
**A**: 嘗試以下調整：
- 增大 `bg_blur_ksize`（如從101增加到151）
- 啟用 `enable_contrast_stretch=True`
- 調整對比拉伸的百分位數

### Q2: SimpleBlobDetector檢測不到孔洞？
**A**: 可能是參數過於嚴格：
- 降低 `minCircularity`（如從0.7降到0.6）
- 降低 `minConvexity`（如從0.8降到0.7）
- 調整 `minArea` 和 `maxArea` 範圍
- 檢查 `blobColor` 是否正確（255或0）

### Q3: 太多孔洞被判定為異常？
**A**: 放寬異常檢測閾值：
- 降低 `min_circularity`（如從0.65降到0.6）
- 擴大 `area_ratio` 範圍（如0.4-2.0）
- 增大 `max_aspect_ratio`（如從1.5增到2.0）
- 增大 `max_roundness_tir`（如從5.0增到8.0）

### Q4: 想要更嚴格的孔洞檢測？
**A**: 提高各項閾值：
- 提高 `minCircularity`（SimpleBlobDetector）到0.8
- 提高 `min_circularity`（異常檢測）到0.75
- 縮小 `area_ratio` 範圍（如0.7-1.3）

## 對比原始方法

| 特性 | 原始 `detect_otsu_gauss` | 增強版 `detect_otsu_gauss_enhanced` |
|------|------------------------|----------------------------------|
| 背景校正 | ❌ 無 | ✅ 有（大高斯模糊估計背景） |
| 對比拉伸 | ❌ 無 | ✅ 可選 |
| 形態學運算 | ✅ 基本（通過post_clean） | ✅ 可配置（開/閉運算迭代次數） |
| 圓形檢測 | ❌ 僅輪廓 | ✅ SimpleBlobDetector（可選） |
| 異常檢測 | ❌ 無 | ✅ 多指標分類 |
| 適用場景 | 均勻光照、簡單背景 | 不均勻光照、複雜背景、有污點 |

## 進階使用

### 自定義背景校正方法

如果需要使用不同的背景估計方法，可以直接調用：

```python
from detect import background_correction, contrast_stretch
import cv2

gray = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)

# 使用自定義的背景模糊核大小
corrected = background_correction(gray, ksize=151)

# 使用自定義的對比拉伸參數
stretched = contrast_stretch(corrected, low_percentile=1, high_percentile=99)
```

### 單獨使用異常孔洞檢測

```python
from detect import is_anomaly_hole, compute_circularity

# 對單個孔洞進行檢測
stats = {...}  # contour_stats()返回的統計資訊
median_area = 1000.0  # 所有孔洞的中位數面積

is_anomaly, reasons = is_anomaly_hole(stats, median_area)

if is_anomaly:
    print(f"異常孔洞，原因：{reasons}")
else:
    print("正常孔洞")
```

## 輸出說明

### classify_holes() 返回值結構

```python
{
    "normal_indices": [0, 2, 3, 5, ...],      # 正常孔洞的索引列表
    "anomaly_indices": [1, 4, 6, ...],        # 異常孔洞的索引列表
    "anomaly_details": [                       # 異常孔洞詳細資訊
        {
            "index": 1,                        # 孔洞索引
            "stats": {...},                    # 統計資訊字典
            "circularity": 0.62,               # 圓度值
            "reasons": ["圓度不足(0.620)", "面積過大(1.85x中位數)"]
        },
        ...
    ],
    "median_area": 1234.5                      # 中位數面積
}
```

## 總結

增強版檢測方法通過以下方式改善了孔洞檢測：

1. **背景校正**：有效處理不均勻光照和漸變背景
2. **對比增強**：凸顯孔洞與背景的差異
3. **圓形特徵檢測**：專門針對圓形孔洞，自動排除雜質
4. **異常分類**：基於多種指標識別變形、污染的孔洞

這些改進使檢測在複雜背景和不完好孔洞的情況下更加穩定可靠。

## 相關文件

- `config.py`: 所有配置參數
- `detection_methods.py`: 檢測方法實現（第243-547行）
- `circle_analysis.py`: 形狀分析和異常檢測（第405-562行）
- `main.py`: 使用示例
