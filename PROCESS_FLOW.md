# 孔位檢測流程總覽

本檔聚合 `detect/` 資料夾內的程式與說明文件，説明你一次掌握從影像輸入、孔位檢測、擬合量測到輸出報表的完整流程。若需快速查詢詳細設定，可再對照原有的 README/指南。

## 資料夾速覽

| 類別 | 主要檔案 | 功能摘要 |
| --- | --- | --- |
| 核心模組 | `config.py`, `__init__.py` | 路徑與參數集中設定，並將所有 API 導出。 |
| 影像輸入 | `image_io.py` | 灰階讀檔、遮罩清理。 |
| 孔位檢測 | `detection_methods.py` | 含 Otsu 系列、Hough、連通元件、異常與智慧選擇等實作。 |
| 圓擬合與統計 | `circle_analysis.py` | 多種擬合、輪廓過濾、圓度計算與異常判斷。 |
| 視覺化與輸出 | `visualization.py`, `grid_layout.py`, `run.py`, `main.py` | 繪製覆疊、網格定位、CSV/圖片輸出與 CLI。 |
| 文件 | `README.md`, `ENHANCED_DETECTION_README.md`, `ANOMALY_DETECTION_GUIDE.md`, `HOUGH_CIRCLES_GUIDE.md`, `INTEGRATION_SUMMARY.md`, `MULTI_METHODS_README.md` | 針對特定功能的操作指南。 |
| 範例與測試 | `example_anomaly_detection.py`, `test/` | 驗證腳本、測試影像、整合輸出。 |

## 端到端流程

1. **配置輸入與方法**  
   - 在 `config.py` 設定 `IMAGE_PATH` 或 `BATCH_DIR`、`OUTDIR` 以及 `CSV_MEAS_PATH`（對應量測標籤）。  
   - 選擇 `DETECT_METHOD`，可透過環境變數覆蓋，或讓 `smart` 模式自動決策。

2. **讀檔預處理** (`image_io.read_gray`)  
   - 將影像轉為 `uint8` 灰階，並在 `post_clean` 中以橢圓核進行 `open/close` 清理，以便後續二值化。

3. **孔位檢測** (`detection_methods.auto_polarity`)  
   - 選定方法後完成二值化、背景校正、DoG、Hough 或連通元件處理。  
   - 得到遮罩 `mask`、輪廓陣列 `contours` 以及黑/白極性判定。

4. **輪廓過濾與圓擬合** (`circle_analysis.filter_and_stats`)  
   - 依輪廓面積、圓度自動過濾噪點，並依指定擬合法（預設最小外接圓）計算 `cx, cy, fit_r`、圓度、TIR 等統計。  
   - `filter_and_stats_all_methods` 可一次輸出 min-enclosing、least-squares、optimal、hough 四種結果供比較。

5. **網格定位與比例換算** (`visualization.annotate_and_compute`, `grid_layout.assign_grid`)  
   - 以視覺化排序（左→右、上→下）對應 CSV 標籤並取得 `row/col`。  
   - 以第一顆孔位的實測/像素徑計算比例係數 `a`，產生 `diameter_px`、`y'` 實際尺寸。

6. **標註與輸出** (`visualization.draw_overlay`, `draw_true_circle`, `grid_layout.save_csv`)  
   - 產生 `mask.png`、`overlay.png`、`{method}.png`（含三行註記：CSV 標籤、像素直徑、換算長度）。  
   - 依單一或多擬合法輸出 `{stem}_{method}_results.csv` 或 `{stem}_all_methods.csv`，同時寫出 `csv_schema.json`。

7. **批次與 CLI 控制**  
   - `main.py`：模組化流程（供 `python -m detect.main` 或外部程式調用）。  
   - `run.py`：完整 CLI，支援 `--method`、`--all-methods`、`DETECT_METHOD=...` 搭配批次輸入。

## 檢測核心模組

| 方法 | 入口函式 / 主要流程 | 適用情境 |
| --- | --- | --- |
| Otsu + Gaussian (`detect_otsu_gauss`) | 雙極性 Otsu 二值化 + `post_clean`，以圓度評分選擇極性。 | 光源均勻、孔洞對比清晰。 |
| 自適應閾值 (`detect_adaptive`) | `cv2.adaptiveThreshold` + 形態學清理。 | 亮度局部變化大。 |
| 背景校正強化 (`detect_otsu_gauss_enhanced`) | `background_correction` → 對比拉伸 → Otsu → 形態學 → `SimpleBlobDetector`。 | 大面積亮度飄移、需嚴格幾何篩選。 |
| 增強 + 統計異常 (`detect_otsu_gauss_with_anomaly_detection`) | 延續增強流程但保留所有輪廓，使用統計閾值判定異常。 | 需列出所有孔位並額外標記異常。 |
| Robust 異常 (`detect_anomaly`) | 中值背景、DoG、Robust Z-score、最小面積濾波。 | 噪聲高或形狀破裂的特寫影像。 |
| HoughCircles (`detect_hough_circles`) | 高斯模糊後直接以梯度 Hough 尋圓並轉為輪廓。 | 規則圓孔、背景乾淨且希望快速得結果。 |
| Otsu + 連通元件 (`detect_otsu_components`) | Otsu 反相 + connected components + 面積/圓度/寬高比門檻。 | 高噪聲、有明顯亮環的工件 (如 `t_6` 系列)。 |
| 智慧模式 (`detect_smart`) | 先分析 Laplacian 雜訊與亮度變異決策，再自動呼叫 Hough 或 Otsu+Components。 | 影像狀況未知，需要自動判斷。 |

所有方法都會回傳標準化的 `mask, contours, polarity`，確保後續統計模組無需感知細節。

## 圓擬合與統計

- `fit_circle_min_enclosing`、`fit_circle_least_squares`、`fit_circle_optimal`、`fit_circle_hough` 在 `circle_analysis.py` 中提供不同擬合法，並可透過 `run.py --method ...` 選擇。  
- `contour_stats` 計算面積、周長、外接框、`roundness_4pi`、`roundness_rms`、`roundness_tir`、`r_max/r_min` 等量測。  
- `filter_and_stats` 會依整體半徑中位數動態決定允許的面積區間，避免把灰塵誤認為孔位；`filter_and_stats_all_methods` 則方便製作 `{stem}_comparison.png` 與整合 CSV。  
- `classify_holes` 可在量測完後再依 `ANOMALY_HOLE_PARAMS` 進行次級異常標記。

## 異常孔位決策

1. **檢測階段異常** (`detect_otsu_gauss_with_anomaly_detection`、`detect_anomaly`)  
   - 綜合面積、圓度、面積倍率、寬高比、TIR 等條件，於遮罩產生後直接列出 `anomaly_details`。  
   - `example_anomaly_detection.py` 示範如何印出原因並產生彩色結果。

2. **量測階段異常** (`circle_analysis.classify_holes`)  
   - 使用量測得到的 `stats` 與中位面積計算 `area_ratio`、`circularity`、`roundness_tir`，並以 `ANOMALY_HOLE_PARAMS` 中的閾值（可在 `config.py` 維護）進行分類。  
   - 適合在不同檢測方法間共用同一套異常判準。

## 視覺化與輸出格式

- `visualization.draw_overlay`：於灰階圖上描繪輪廓、幾何中心，方便肉眼確認。  
- `visualization.annotate_and_compute`：在彩圖上繪製擬合圓、CSV 標籤、像素直徑/換算長度，並回傳網格資訊與比例係數。  
- `grid_layout.assign_grid` 以座標自動推論行列數；`order_indices_lr_then_tb` 保證輸出順序一致。  
- CSV 主要欄位：孔位 ID、行列、幾何中心、擬合中心/半徑、三種圓度、實/像素直徑、`y'`、比例係數 `a`、CSV 標籤、`fit_method`。多方法 CSV 另包含 `method/r_max/r_min/r_mean`。  
- `run.py` 結束時會產生 `csv_schema.json`（欄位解釋），並於 `OUTDIR/det_{DETECT_METHOD}/` 下保存所有影像與 CSV。

## 指令與腳本

- `python run.py`：依 `config.py` 目前設定執行單一擬合；`--method` 換擬合法，`--all-methods` 產出比對圖/CSV。  
- `DETECT_METHOD=otsu_components python run.py --method least_squares`：以連通元件檢測孔位、以最小平方擬合。  
- `python -m detect.main`：走模組化 `process_one` 流程，可整合到外部程式。  
- `python example_anomaly_detection.py test/s_1.png`：快速檢驗異常檢測並輸出彩圖。  
- 測試 (`test/`):  
  - `test/test_smart_detection.py`：列舉所有測試圖，比較智慧模式 vs. Hough vs. Otsu+Components。  
  - `test/b.py`, `test/t.py`, `test/w.py`：針對特定素材的調參腳本，`test/output/` 內含對照結果。  
  - `test/t_*`、`s_*` 影像可用於復現文件中提到的案例。

## 參數調校總表

| 區塊 (`config.py`) | 重要鍵值 | 作用 |
| --- | --- | --- |
| Global I/O | `IMAGE_PATH`, `OUTDIR`, `BATCH_DIR`, `CSV_MEAS_PATH`, `GRID_ROWS/COLS` | 控制輸入來源、輸出資料夾與網格推論。 |
| 檢測方法 | `DETECT_METHOD`, `OUTPUT_SUBDIR_BY_METHOD` | 決定預設方法並按方法建立輸出子資料夾。 |
| 異常初步檢測 | `ANOMALY_PARAMS` | 背景 kernel、DoG、Z-score 閾值等。 |
| 背景校正/增強 | `BACKGROUND_CORRECTION_PARAMS`、`BLOB_DETECTOR_PARAMS` | 控制高斯核、對比拉伸、形態次數、blob 尺寸/圓度等。 |
| 圓心異常判準 | `ANOMALY_HOLE_PARAMS` | 圓度、面積倍率、寬高比、TIR 閾值。 |
| Hough | `HOUGH_CIRCLES_PARAMS` | `dp`, `min_dist`, `radius` 範圍、`acc_thresh`, `canny_high`。 |
| Otsu+Components | `OTSU_COMPONENTS_PARAMS` | 面積界線、寬高比例、二值化模式。 |
| 智慧模式 | `SMART_DETECTION_PARAMS` | 雜訊/亮度變異閾值、預設 fallback、是否啟用自動選擇。 |

`requirements.txt` 指定的 `opencv-python`, `numpy`, `pandas`, `scipy`, `scikit-learn` 需先安裝，否則某些擬合法或統計會失敗。

## 測試與驗證節奏

1. 調整 `config.py` 後，先以代表性影像（例如 `test/s_1.png`, `test/t_6.png`）跑 `python run.py --all-methods`，觀察 `comparison.png`。  
2. 使用 `test/test_smart_detection.py` 產出 `*_smart_detection.png`，確認智慧模式的選擇理由（輸出會列出雜訊/亮度指標）。  
3. 若導入新檢測方法，需確保 `auto_polarity`、`run.py`、`__init__.py` 皆已匯出，並在 `INTEGRATION_SUMMARY.md` 類型文件更新說明。  
4. 檢查 `test/output/` 內的 `*_verified.png` 以對照文件中的基準結果。

## 相關文件索引

- `README.md`：資料夾介紹與基本使用。  
- `ENHANCED_DETECTION_README.md`：背景校正 + SimpleBlobDetector + 異常檢測詳細說明。  
- `ANOMALY_DETECTION_GUIDE.md`：`detect_otsu_gauss_with_anomaly_detection` 使用範例與流程圖。  
- `HOUGH_CIRCLES_GUIDE.md`：Hough 參數含義、案例與常見問答。  
- `INTEGRATION_SUMMARY.md`：Hough 方法整合歷程、測試成果。  
- `MULTI_METHODS_README.md`：多擬合法 CLI 流程與輸出格式。

此文件可做為「起點地圖」，搭配上述各專題文件與程式碼即可迅速定位所需資訊，並依產品需求調整整個孔位檢測流程。
