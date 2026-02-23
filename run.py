#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
孔洞檢測執行腳本
使用方法：
    python run.py                                    # 使用預設設定 (min_enclosing)
    python run.py --method min_enclosing            # 指定單一方法
    python run.py --method least_squares            # 指定單一方法
    python run.py --method optimal                  # 指定單一方法
    python run.py --method hough                    # 指定單一方法
    python run.py --all-methods                     # 使用所有方法
    DETECT_METHOD=adaptive python run.py            # 切換檢測方法
"""

import sys
import glob
import cv2
import argparse
import json
from pathlib import Path

from image_io import read_gray, post_clean
from detection_methods import auto_polarity
from circle_analysis import filter_and_stats, filter_and_stats_all_methods
from visualization import draw_overlay, annotate_and_compute, draw_multiple_circles
from grid_layout import load_measure_labels, save_csv, save_csv_all_methods, assign_grid, order_indices_lr_then_tb
from config import (
    IMAGE_PATH, OUTDIR, BATCH_DIR, BATCH_GLOB, CSV_MEAS_PATH,
    GRID_ROWS, GRID_COLS, FONT_SCALE, THICKNESS, DETECT_METHOD
)


def process_one(img_path: Path, outdir: Path, labels_from_csv, rows=None, cols=None,
                font_scale=FONT_SCALE, thickness=THICKNESS, fit_method="min_enclosing"):
    """
    處理單張圖像（單一方法）

    Args:
        img_path: 圖像檔案路徑
        outdir: 輸出資料夾
        labels_from_csv: CSV標籤列表
        rows: 網格行數
        cols: 網格列數
        font_scale: 字體大小
        thickness: 線條粗細
        fit_method: 擬合方法

    Returns:
        bool: 處理是否成功
    """
    gray = read_gray(str(img_path))
    mask, contours, _ = auto_polarity(gray, DETECT_METHOD)
    filtered, stats = filter_and_stats(contours, fit_method)
    overlay = draw_overlay(gray, filtered)
    base_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # --- 繪製三行標註 & 計算 a / x / y′ ---
    counters_img, grid_info, a, diam_px_list, yprime_list, unit0 = annotate_and_compute(
        base_bgr, stats, labels_from_csv, rows, cols, font_scale, thickness
    )

    # 為了 CSV 匯出，需要將「每個 i 的視覺順序 rank」回傳
    centers = [(s["cx"], s["cy"]) for s in stats]
    row_idx, col_idx, R, C = grid_info
    order = order_indices_lr_then_tb(row_idx, col_idx, R, C)
    # 建一個 i -> rank 的映射
    inv_rank = {idx: rank for rank, idx in enumerate(order)}
    rows_order_idx_map = [inv_rank[i] for i in range(len(stats))]

    stem = img_path.with_suffix("").name
    outdir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outdir / f"{stem}_mask.png"), mask)
    cv2.imwrite(str(outdir / f"{stem}_overlay.png"), overlay)
    cv2.imwrite(str(outdir / f"{stem}_{fit_method}.png"), counters_img)

    # CSV 儲存（含新增欄位）
    save_csv(
        outdir / f"{stem}_{fit_method}_results.csv",
        stats, grid_info,
        diam_px_list, yprime_list, a, unit0, labels_from_csv, rows_order_idx_map, fit_method
    )

    print(f"[OK] {img_path.name}: {len(stats)} holes | method={fit_method} | a={a:.8f}")
    return True


def process_one_multi_methods(img_path: Path, outdir: Path, labels_from_csv, rows=None, cols=None,
                             font_scale=FONT_SCALE, thickness=THICKNESS):
    """
    使用多種擬合方法處理單張圖像

    Args:
        img_path: 圖像檔案路徑
        outdir: 輸出資料夾
        labels_from_csv: CSV標籤列表
        rows: 網格行數
        cols: 網格列數
        font_scale: 字體大小
        thickness: 線條粗細

    Returns:
        bool: 處理是否成功
    """
    gray = read_gray(str(img_path))
    mask, contours, _ = auto_polarity(gray, DETECT_METHOD)
    filtered, stats_all = filter_and_stats_all_methods(contours)
    overlay = draw_overlay(gray, filtered)
    base_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 為每種方法生成單獨的結果
    methods = ["min_enclosing", "least_squares", "optimal", "hough"]
    stem = img_path.with_suffix("").name
    outdir.mkdir(parents=True, exist_ok=True)
    
    # 保存遮罩和疊加圖
    cv2.imwrite(str(outdir / f"{stem}_mask.png"), mask)
    cv2.imwrite(str(outdir / f"{stem}_overlay.png"), overlay)
    
    # 為每種方法生成單獨的結果
    for method in methods:
        if method in stats_all and len(stats_all[method]) > 0:
            stats = stats_all[method]
            
            # 計算比例係數（使用第一顆圓）
            if len(stats) > 0 and len(labels_from_csv) > 0:
                first_stats = stats[0]
                x0_px = int(round(2.0 * first_stats["fit_r"]))
                
                # 從 CSV 第 1 筆解析 y0 與單位
                import re
                mnum = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", labels_from_csv[0])
                y0_num = float(mnum.group(0)) if mnum else 1.0
                munit = re.search(r"[a-zA-ZμmMm]+(?:/[a-zA-Z]+)?", labels_from_csv[0])
                unit0 = munit.group(0) if munit else ""
                
                a = y0_num / x0_px if x0_px > 0 else 1.0
            else:
                a = 1.0
                unit0 = ""
            
            # 計算像素直徑和y'
            diam_px_list = []
            yprime_list = []
            for s in stats:
                dpx_px = int(round(2.0 * float(s["fit_r"])))
                ypr = a * dpx_px
                diam_px_list.append(dpx_px)
                yprime_list.append(ypr)
            
            # 生成網格資訊
            centers = [(s["cx"], s["cy"]) for s in stats]
            row_idx, col_idx, R, C = assign_grid(centers, rows, cols)
            order = order_indices_lr_then_tb(row_idx, col_idx, R, C)
            inv_rank = {idx: rank for rank, idx in enumerate(order)}
            rows_order_idx_map = [inv_rank[i] for i in range(len(stats))]
            
            # 生成標註圖像
            counters_img, grid_info, _, _, _, _ = annotate_and_compute(
                base_bgr.copy(), stats, labels_from_csv, rows, cols, font_scale, thickness
            )
            
            # 保存單一方法的結果
            cv2.imwrite(str(outdir / f"{stem}_{method}.png"), counters_img)
            
            # 保存CSV
            save_csv(
                outdir / f"{stem}_{method}_results.csv",
                stats, grid_info,
                diam_px_list, yprime_list, a, unit0, labels_from_csv, rows_order_idx_map, method
            )
    
    # 生成所有方法比較圖
    comparison_img = base_bgr.copy()
    comparison_img = draw_multiple_circles(comparison_img, stats_all)
    cv2.imwrite(str(outdir / f"{stem}_comparison.png"), comparison_img)
    
    # 保存所有方法的綜合CSV
    if len(stats_all[methods[0]]) > 0:
        centers = [(s["cx"], s["cy"]) for s in stats_all[methods[0]]]
        row_idx, col_idx, R, C = assign_grid(centers, rows, cols)
        order = order_indices_lr_then_tb(row_idx, col_idx, R, C)
        inv_rank = {idx: rank for rank, idx in enumerate(order)}
        rows_order_idx_map = [inv_rank[i] for i in range(len(stats_all[methods[0]]))]
        
        save_csv_all_methods(
            outdir / f"{stem}_all_methods.csv",
            stats_all, (row_idx, col_idx, R, C), labels_from_csv, rows_order_idx_map
        )
    
    print(f"[OK] {img_path.name}: {len(filtered)} holes processed with {len(methods)} methods")
    return True


def generate_csv_schema_json(outdir: Path, all_methods=False):
    """
    生成 CSV 變數解釋的 JSON schema 文件
    
    Args:
        outdir: 輸出目錄
        all_methods: 是否包含所有方法的 schema
    """
    schema = {
        "description": "孔洞檢測系統 CSV 變數說明",
        "variables": {
            "id": "孔洞編號，用於識別不同的孔洞",
            "row": "網格行位置，影響孔洞的排列順序",
            "col": "網格列位置，影響孔洞的排列順序",
            "cx": "輪廓中心X座標，決定孔洞在圖像中的水平位置",
            "cy": "輪廓中心Y座標，決定孔洞在圖像中的垂直位置",
            "fit_cx": "擬合圓心X座標，影響圓形擬合的準確性",
            "fit_cy": "擬合圓心Y座標，影響圓形擬合的準確性",
            "fit_r": "擬合圓半徑，決定圓形的大小",
            "roundness_4pi": "4π面積/周長²真圓度，值越接近1表示越接近正圓",
            "roundness_rms": "RMS真圓度，基於點到圓邊界距離的均方根誤差",
            "roundness_tir": "TIR真圓度，最大直徑減最小直徑的一半，值越小表示越圓",
            "real_diameter": "擬合圓直徑，直接影響圓形大小的測量",
            "diameter_px": "像素直徑，用於實際長度換算的基礎",
            "yprime": "換算後的實際長度，將像素轉換為真實尺寸",
            "yprime_unit": "實際長度單位，如mm、μm等",
            "a": "像素到實際長度的比例係數，影響測量精度",
            "csv_label": "對應的CSV標籤，用於與原始數據對應",
            "fit_method": "使用的擬合方法，影響圓形擬合的結果"
        }
    }
    
    if all_methods:
        schema["additional_variables"] = {
            "method": "擬合方法名稱，用於比較不同方法的結果",
            "r_max": "最大半徑，影響真圓度計算",
            "r_min": "最小半徑，影響真圓度計算",
            "r_mean": "平均半徑，用於評估圓形的平均大小"
        }
    
    # 保存 JSON schema 文件
    schema_path = outdir / "csv_schema.json"
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)
    
    print(f"[INFO] 簡化 CSV schema 已生成: {schema_path}")
    return schema_path


def parse_args():
    """解析命令行參數"""
    parser = argparse.ArgumentParser(
        description="孔洞檢測執行腳本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用範例:
  python run.py                                    # 使用預設設定 (min_enclosing)
  python run.py --method min_enclosing            # 指定單一方法
  python run.py --method least_squares            # 指定單一方法
  python run.py --method optimal                  # 指定單一方法
  python run.py --method hough                    # 指定單一方法
  python run.py --all-methods                     # 使用所有方法
  DETECT_METHOD=adaptive python run.py            # 切換檢測方法
        """
    )
    
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--method", 
        choices=["min_enclosing", "least_squares", "optimal", "hough"],
        default="min_enclosing",
        help="選擇單一真圓度算法 (預設: min_enclosing)"
    )
    group.add_argument(
        "--all-methods", 
        action="store_true",
        help="使用所有真圓度算法進行比較"
    )
    
    return parser.parse_args()


def main():
    """主函式"""
    args = parse_args()
    
    if not CSV_MEAS_PATH.exists():
        print(f"[ERR] CSV not found: {CSV_MEAS_PATH}")
        sys.exit(3)

    # 載入標籤（同時抓出數字與單位，主要仍用 label 字串顯示）
    labels_from_csv, _, _ = load_measure_labels(CSV_MEAS_PATH)

    if BATCH_DIR is not None:
        targets = [Path(p) for p in glob.glob(str(Path(BATCH_DIR) / BATCH_GLOB))]
    else:
        targets = [IMAGE_PATH]

    outdir = OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)
    
    for p in targets:
        if not p.exists():
            print(f"[WARN] file not found, skip: {p}")
            continue
            
        if args.all_methods:
            # 使用所有方法
            process_one_multi_methods(p, outdir, labels_from_csv, rows=GRID_ROWS, cols=GRID_COLS)
        else:
            # 使用單一方法
            process_one(p, outdir, labels_from_csv, rows=GRID_ROWS, cols=GRID_COLS, fit_method=args.method)

    print(f"Output directory: {OUTDIR}")
    
    # 生成 CSV schema JSON 文件
    generate_csv_schema_json(outdir, all_methods=args.all_methods)
    
    if args.all_methods:
        print("Generated files for each method:")
        print("  - {stem}_min_enclosing.png & {stem}_min_enclosing_results.csv")
        print("  - {stem}_least_squares.png & {stem}_least_squares_results.csv")
        print("  - {stem}_optimal.png & {stem}_optimal_results.csv")
        print("  - {stem}_hough.png & {stem}_hough_results.csv")
        print("  - {stem}_comparison.png (all methods overlay)")
        print("  - {stem}_all_methods.csv (comprehensive comparison)")
        print("  - csv_schema.json (CSV variables explanation)")
    else:
        print(f"Generated files for {args.method} method:")
        print(f"  - {{stem}}_{args.method}.png & {{stem}}_{args.method}_results.csv")
        print("  - csv_schema.json (CSV variables explanation)")


if __name__ == "__main__":
    main()