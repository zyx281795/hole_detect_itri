#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
孔洞檢測主程式
"""

import sys
import glob
import cv2
from pathlib import Path

from . import (
    read_gray, auto_polarity, filter_and_stats, draw_overlay,
    annotate_and_compute, load_measure_labels, save_csv,
    assign_grid, order_indices_lr_then_tb,
    IMAGE_PATH, OUTDIR, BATCH_DIR, BATCH_GLOB, CSV_MEAS_PATH,
    GRID_ROWS, GRID_COLS, FONT_SCALE, THICKNESS, DETECT_METHOD
)


def process_one(img_path: Path, outdir: Path, labels_from_csv, rows=None, cols=None,
                font_scale=FONT_SCALE, thickness=THICKNESS):
    """
    處理單張圖像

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
    filtered, stats = filter_and_stats(contours)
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
    cv2.imwrite(str(outdir / f"{stem}_truecircle.png"), counters_img)

    # CSV 儲存（含新增欄位）
    save_csv(
        outdir / f"{stem}_results.csv",
        stats, grid_info,
        diam_px_list, yprime_list, a, unit0, labels_from_csv, rows_order_idx_map
    )

    print(f"[OK] {img_path.name}: {len(stats)} holes | a={a:.8f}")
    return True


def main():
    """主函式"""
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
        process_one(p, outdir, labels_from_csv, rows=GRID_ROWS, cols=GRID_COLS)

    print(f"Output directory: {OUTDIR}")


if __name__ == "__main__":
    main()