# 多種擬合方法孔洞檢測系統

## 概述

本系統已整合到主要的 `run.py` 腳本中，提供多種圓形擬合方法，讓您可以比較不同擬合演算法的效果。現在可以透過命令行參數輕鬆選擇單一算法或所有算法進行比較。

## 新增的擬合方法

1. **最小外接圓 (min_enclosing)** - 原始方法
   - 使用 OpenCV 的 `minEnclosingCircle`
   - 完全包圍輪廓的最小圓

2. **最小二乘法 (least_squares)**
   - 使用 scipy 優化進行精確擬合
   - 最小化所有點到圓邊界的距離平方和

3. **最佳擬合圓 (optimal)**
   - 使用幾何中心作為圓心
   - 計算平均半徑

4. **Hough 變換 (hough)**
   - 使用 OpenCV 的 HoughCircles
   - 基於累積投票的圓形檢測

5. **自適應擬合 (adaptive)** ⭐ **新功能**
   - 基於真圓度目標進行迭代調整
   - 動態調整圓心位置和半徑
   - 目標：使真圓度趨向於0（完美正圓）

6. **迭代優化 (iterative)** ⭐ **新功能**
   - 使用 scipy 優化最小化真圓度
   - 數學上最優的自適應擬合
   - 適合高精度要求的場合

## 使用方法

### 安裝依賴

```bash
pip install -r requirements.txt
```

### 執行多種擬合方法

```bash
# 使用所有擬合方法進行比較
python run.py --all-methods

# 指定單一擬合方法
python run.py --method min_enclosing    # 最小外接圓
python run.py --method least_squares    # 最小二乘法
python run.py --method optimal          # 最優擬合
python run.py --method hough            # Hough 變換

# 使用預設方法（最小外接圓）
python run.py
```

### 切換檢測方法

```bash
DETECT_METHOD=adaptive python run.py --all-methods
DETECT_METHOD=otsu_gauss python run.py --all-methods
DETECT_METHOD=anomaly python run.py --all-methods
```

### 查看幫助

```bash
python run.py --help
```

## 輸出文件

對於每張輸入圖像，系統會生成以下文件：

### 單一方法結果
- `{stem}_min_enclosing.png` - 最小外接圓結果圖
- `{stem}_min_enclosing_results.csv` - 最小外接圓數據
- `{stem}_least_squares.png` - 最小二乘法結果圖
- `{stem}_least_squares_results.csv` - 最小二乘法數據
- `{stem}_optimal.png` - 最佳擬合圓結果圖
- `{stem}_optimal_results.csv` - 最佳擬合圓數據
- `{stem}_hough.png` - Hough 變換結果圖
- `{stem}_hough_results.csv` - Hough 變換數據

### 比較結果
- `{stem}_comparison.png` - 所有方法疊加比較圖
- `{stem}_all_methods.csv` - 所有方法的綜合比較數據

### 通用文件
- `{stem}_mask.png` - 二值化遮罩
- `{stem}_overlay.png` - 輪廓疊加圖

## CSV 數據格式

### 單一方法 CSV
包含以下欄位：
- `id`, `row`, `col` - 識別和位置信息
- `cx`, `cy` - 輪廓中心
- `fit_cx`, `fit_cy`, `fit_r` - 擬合圓參數
- `roundness_4pi`, `roundness_rms`, `roundness_tir` - 真圓度指標
- `real_diameter` - 擬合圓直徑
- `diameter_px` - 像素直徑
- `yprime` - 換算後的實際長度
- `yprime_unit` - 單位
- `scale_a` - 比例係數
- `csv_label` - CSV 標籤
- `fit_method` - 擬合方法

### 綜合比較 CSV
包含所有方法的數據，額外欄位：
- `method` - 擬合方法名稱
- `r_max`, `r_min`, `r_mean` - 半徑統計

## 視覺化說明

### 比較圖顏色編碼
- 黃色 - 最小外接圓
- 青色 - 最小二乘法
- 洋紅色 - 最佳擬合圓
- 藍色 - Hough 變換

## 技術細節

### 擬合方法特點

1. **最小外接圓**: 保證完全包圍，適合需要保守估計的場合
2. **最小二乘法**: 數學上最優，適合噪聲較少的數據
3. **最佳擬合圓**: 簡單快速，適合大致估算
4. **Hough 變換**: 基於累積投票，適合部分遮擋的情況

### 性能考慮

- Hough 變換計算時間較長
- 最小外接圓和最佳擬合圓速度最快
- 建議根據數據特點選擇合適的方法

## 故障排除

如果遇到導入錯誤，請確保安裝了所有依賴：

```bash
pip install opencv-python numpy pandas scipy scikit-learn
```

如果某種擬合方法失敗，系統會自動回退到最小外接圓方法。
