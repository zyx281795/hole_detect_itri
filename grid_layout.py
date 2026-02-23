#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
網格排列與CSV匯出功能模組
"""

import csv
import math
import re
import numpy as np
import pandas as pd
from pathlib import Path


def infer_rows_cols(n, rows=None, cols=None):
    """
    推斷網格的行列數

    Args:
        n: 總數量
        rows: 指定的行數 (可選)
        cols: 指定的列數 (可選)

    Returns:
        tuple: (行數, 列數)
    """
    if rows is None and cols is None:
        rows = int(round(math.sqrt(n)))
        cols = int(round(n / max(rows, 1)))
        if rows * cols < n:
            cols += 1
    elif rows is not None and cols is None:
        cols = math.ceil(n / rows)
    elif rows is None and cols is not None:
        rows = math.ceil(n / cols)
    return rows, cols


def assign_grid(centers, rows=None, cols=None):
    """
    將圓心座標分配到網格位置

    Args:
        centers: 圓心座標列表 [(x, y), ...]
        rows: 指定的行數 (可選)
        cols: 指定的列數 (可選)

    Returns:
        tuple: (行索引列表, 列索引列表, 總行數, 總列數)
    """
    n = len(centers)
    rows, cols = infer_rows_cols(n, rows, cols)

    ys = np.array([c[1] for c in centers])
    order_y = np.argsort(ys)
    splits = np.array_split(order_y, rows)

    row_map = {}
    for r, ids in enumerate(splits):
        xs = [(i, centers[i][0]) for i in ids]
        xs.sort(key=lambda t: t[1])
        for c, (i, _) in enumerate(xs):
            row_map[i] = (r, c)

    row = [row_map[i][0] for i in range(n)]
    col = [row_map[i][1] for i in range(n)]
    return row, col, rows, cols


def order_indices_lr_then_tb(row_idx, col_idx, R, C):
    """
    按照左到右、上到下的順序排列索引

    Args:
        row_idx: 行索引列表
        col_idx: 列索引列表
        R: 總行數
        C: 總列數

    Returns:
        list: 排序後的索引列表
    """
    triples = [(col_idx[i], row_idx[i], i) for i in range(len(row_idx))]
    triples.sort(key=lambda t: (t[0], t[1]))
    return [i for (_, __, i) in triples]


def load_measure_labels(csv_path: Path):
    """
    載入CSV檔案中的測量標籤

    Args:
        csv_path: CSV檔案路徑

    Returns:
        tuple: (標籤列表, 數值列表, 單位列表)
    """
    df = pd.read_csv(str(csv_path), encoding="utf-8")
    vals = df["實測值"].astype(str).tolist()
    units = df["單位"].astype(str).tolist()
    labels = [f"{v} {u}".strip() for v, u in zip(vals, units)]

    # 同時保留數字與單位，方便後續計算
    nums = []
    for v in vals:
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v)
        nums.append(float(m.group(0)) if m else np.nan)

    return labels, nums, units


def save_csv(csv_path: Path, stats, grid_info, diam_px_list, yprime_list, a, yprime_unit, labels_in_csv_order, rows_order_idx_map, fit_method="min_enclosing"):
    """
    儲存檢測結果到CSV檔案

    追加欄位：
      - real_diameter：擬合圓的直徑（fit_diam），代表真圓的直徑
      - diameter_px：以擬合半徑計的像素直徑
      - yprime：以 a*直徑換算的實際長度
      - yprime_unit：單位（取第一顆的單位）
      - a：此次使用的比例係數
      - csv_label：此孔位對應的 CSV 標籤（若有）
      - fit_method：使用的擬合方法

    Args:
        csv_path: 輸出CSV檔案路徑
        stats: 統計資訊列表
        grid_info: 網格資訊 (row_idx, col_idx, R, C)
        diam_px_list: 像素直徑列表
        yprime_list: y'值列表
        a: 比例係數
        yprime_unit: y'的單位
        labels_in_csv_order: CSV標籤列表
        rows_order_idx_map: 視覺順序映射
        fit_method: 擬合方法名稱
    """
    row_idx, col_idx, R, C = grid_info

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "row", "col", "cx", "cy", "fit_cx", "fit_cy", "fit_r",
            "roundness_4pi", "roundness_rms", "roundness_tir",
            "real_diameter", "diameter_px", "yprime", "yprime_unit", "a", "csv_label", "fit_method"
        ])

        # rows_order_idx_map: i -> 該 i 在視覺順序中的排名（用來對應 CSV label 索引）
        for i, s in enumerate(stats, 1):
            vis_rank = rows_order_idx_map[i-1]
            csv_lab = labels_in_csv_order[vis_rank] if vis_rank < len(labels_in_csv_order) else ""
            w.writerow([
                i, row_idx[i-1], col_idx[i-1],
                s["cx"], s["cy"], s["fit_cx"], s["fit_cy"], s["fit_r"],
                s["roundness_4pi"], s["roundness_rms"], s["roundness_tir"],
                s["fit_diam"], diam_px_list[i-1], yprime_list[i-1], yprime_unit, a, csv_lab, fit_method
            ])


def save_csv_all_methods(csv_path: Path, stats_all, grid_info, labels_in_csv_order, rows_order_idx_map):
    """
    儲存所有擬合方法的檢測結果到CSV檔案

    Args:
        csv_path: 輸出CSV檔案路徑
        stats_all: 所有方法的統計資訊字典
        grid_info: 網格資訊 (row_idx, col_idx, R, C)
        labels_in_csv_order: CSV標籤列表
        rows_order_idx_map: 視覺順序映射
    """
    row_idx, col_idx, R, C = grid_info
    methods = ["min_enclosing", "least_squares", "optimal", "hough"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "row", "col", "method", "cx", "cy", "fit_cx", "fit_cy", "fit_r",
            "roundness_4pi", "roundness_rms", "roundness_tir",
            "real_diameter", "r_max", "r_min", "r_mean", "csv_label"
        ])

        for i in range(len(stats_all[methods[0]])):
            vis_rank = rows_order_idx_map[i]
            csv_lab = labels_in_csv_order[vis_rank] if vis_rank < len(labels_in_csv_order) else ""
            
            for method in methods:
                if i < len(stats_all[method]) and stats_all[method][i] is not None:
                    s = stats_all[method][i]
                    w.writerow([
                        i+1, row_idx[i], col_idx[i], method,
                        s["cx"], s["cy"], s["fit_cx"], s["fit_cy"], s["fit_r"],
                        s["roundness_4pi"], s["roundness_rms"], s["roundness_tir"],
                        s["fit_diam"], s["r_max"], s["r_min"], s["r_mean"], csv_lab
                    ])