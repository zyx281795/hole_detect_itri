#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
標註與視覺化功能模組
"""

import re
import numpy as np
import cv2


def draw_overlay(gray: np.ndarray, contours):
    """
    在灰階圖像上繪製輪廓疊加圖

    Args:
        gray: 灰階圖像
        contours: 輪廓列表

    Returns:
        彩色疊加圖像
    """
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(color, contours, -1, (0, 255, 0), 1)

    for cnt in contours:
        M = cv2.moments(cnt)
        if abs(M["m00"]) < 1e-6:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.circle(color, (cx, cy), 1, (0, 0, 255), -1)

    return color


def draw_true_circle(img, fit_cx, fit_cy, fit_r, color=(255, 255, 0), thickness=1):
    """
    繪製真圓和圓心

    Args:
        img: 目標圖像
        fit_cx: 圓心 x 坐標
        fit_cy: 圓心 y 坐標
        fit_r: 半徑
        color: 圓的顏色
        thickness: 線條粗細

    Returns:
        繪製後的圖像
    """
    if fit_r <= 0:
        return img

    cx_i, cy_i, r_i = int(round(fit_cx)), int(round(fit_cy)), int(round(fit_r))
    cv2.circle(img, (cx_i, cy_i), r_i, color, thickness)  # 圓
    cv2.circle(img, (cx_i, cy_i), 1, (0, 0, 255), -1)    # 圓心
    return img


def draw_multiple_circles(img, stats_all, colors=None):
    """
    繪製多種擬合方法的圓

    Args:
        img: 目標圖像
        stats_all: 所有方法的統計資訊字典
        colors: 每種方法的顏色字典

    Returns:
        繪製後的圖像
    """
    if colors is None:
        colors = {
            "min_enclosing": (255, 255, 0),    # 黃色
            "least_squares": (0, 255, 255),    # 青色
            "optimal": (255, 0, 255),          # 洋紅色
            "hough": (255, 0, 0)               # 藍色
        }
    
    methods = ["min_enclosing", "least_squares", "optimal", "hough"]
    
    for method in methods:
        if method in stats_all and len(stats_all[method]) > 0:
            color = colors.get(method, (128, 128, 128))
            for stats in stats_all[method]:
                if stats is not None:
                    fit_cx, fit_cy, fit_r = stats["fit_cx"], stats["fit_cy"], stats["fit_r"]
                    img = draw_true_circle(img, fit_cx, fit_cy, fit_r, color, 1)
    
    return img


def draw_roundness_visualization(img, fit_cx, fit_cy, r_max, r_min, color=(0, 255, 0), thickness=2):
    """
    繪製真圓度視覺化：外接圓和內切圓

    Args:
        img: 目標圖像
        fit_cx: 圓心 x 坐標
        fit_cy: 圓心 y 坐標
        r_max: 最大半徑（外接圓半徑）
        r_min: 最小半徑（內切圓半徑）
        color: 圓的顏色
        thickness: 線條粗細

    Returns:
        繪製後的圖像
    """
    if r_max <= 0 or r_min <= 0:
        return img

    cx_i, cy_i = int(round(fit_cx)), int(round(fit_cy))
    r_max_i, r_min_i = int(round(r_max)), int(round(r_min))
    
    # 繪製外接圓（最大半徑）
    cv2.circle(img, (cx_i, cy_i), r_max_i, color, thickness)
    
    # 繪製內切圓（最小半徑）
    cv2.circle(img, (cx_i, cy_i), r_min_i, color, thickness)
    
    # 繪製圓心
    cv2.circle(img, (cx_i, cy_i), 2, (0, 0, 255), -1)
    
    # 計算並顯示真圓度
    roundness = (r_max - r_min) / 2.0
    text = f"Roundness: {roundness:.3f}"
    cv2.putText(img, text, (cx_i - 50, cy_i - r_max_i - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return img


def _put_multiline_text(img, base_xy, lines, font_scale, thickness, color=(0, 255, 0), vgap=4, anchor="top"):
    """
    在圖像上放置多行文字

    Args:
        img: 目標圖像
        base_xy: 文字基準點座標
        lines: 文字行列表
        font_scale: 字體大小
        thickness: 線條粗細
        color: 文字顏色
        vgap: 行間距
        anchor: 錨點位置 ('top' 或 'bottom')

    Returns:
        繪製後的圖像
    """
    x, y = base_xy
    y_curr = y
    (H, W) = img.shape[:2]

    # 預估總高
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0] for t in lines]
    total_h = sum(h for (_, h) in sizes) + vgap * (len(lines) - 1 if len(lines) > 0 else 0)

    if anchor == "bottom":
        y_curr = max(0, y - total_h + sizes[0][1])  # 從下往上排

    for idx, t in enumerate(lines):
        (tw, th), base = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        xx = int(round(x - tw / 2))
        yy = int(round(y_curr + th))

        # 邊界保護
        xx = max(0, min(xx, W - tw))
        yy = max(th, min(yy, H - 1))

        cv2.putText(img, t, (xx, yy), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        y_curr += th + vgap

    return img


def annotate_and_compute(img_bgr, stats, labels_in_csv_order, rows=None, cols=None,
                         font_scale=0.5, thickness=1):
    """
    產生：
      - 視覺順序（L->R, T->B）
      - 以第一顆圓校正比例 a
      - 每顆圓三行標註：CSV實測值；x=像素直徑；y'=a*x
      - 回傳 grid_info 與每顆的 diameter_px / yprime / 單位

    Args:
        img_bgr: 彩色圖像
        stats: 統計資訊列表
        labels_in_csv_order: CSV 標籤列表
        rows: 網格行數
        cols: 網格列數
        font_scale: 字體大小
        thickness: 線條粗細

    Returns:
        tuple: (標註後圖像, grid_info, 比例a, 像素直徑列表, y'列表, 單位)
    """
    from grid_layout import assign_grid, order_indices_lr_then_tb

    img = img_bgr.copy()
    n = len(stats)
    if n == 0:
        return img, ([], [], 0, 0), 1.0, [], [], ""

    centers = [(s["cx"], s["cy"]) for s in stats]
    row_idx, col_idx, R, C = assign_grid(centers, rows, cols)
    order = order_indices_lr_then_tb(row_idx, col_idx, R, C)

    # 準備 label 對應（依視覺順序）
    n_use = min(len(stats), len(labels_in_csv_order))
    idx_to_label = {order[k]: labels_in_csv_order[k] for k in range(n_use)}

    # ===== 以第一顆圓（視覺順序）計算比例 a =====
    first_idx = order[0]
    # 第一顆圓的像素直徑（以整數像素為準）
    x0_px = int(round(2.0 * stats[first_idx]["fit_r"]))

    # 從 CSV 第 1 筆解析 y0 與單位（L->R, T->B 對齊）
    y0_num, unit0 = None, ""
    if n_use > 0:
        mnum = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", labels_in_csv_order[0])
        y0_num = float(mnum.group(0)) if mnum else np.nan
        munit = re.search(r"[a-zA-ZμmMm]+(?:/[a-zA-Z]+)?", labels_in_csv_order[0])
        unit0 = munit.group(0) if munit else ""

    a = 1.0
    if n_use > 0 and np.isfinite(y0_num) and x0_px > 0:
        a = y0_num / x0_px

    # ===== 為每顆圓計算像素直徑（整數）與 y' =====
    diam_px_list = []  # 用整數像素
    yprime_list = []
    for s in stats:
        # 確保直徑為奇數：如果半徑是整數，直徑應該是奇數
        fit_r = float(s["fit_r"])
        if fit_r == int(fit_r):  # 如果半徑是整數
            dpx_px = int(2 * fit_r) + 1  # 直徑 = 2*半徑 + 1 (奇數)
        else:
            dpx_px = int(round(2.0 * fit_r))  # 四捨五入
            if dpx_px % 2 == 0:  # 如果是偶數，調整為奇數
                dpx_px += 1
        ypr = a * dpx_px                              # 以 a 換算的實際長度
        diam_px_list.append(dpx_px)
        yprime_list.append(ypr)

    # ===== 寫入影像：三行 =====
    H, W = img.shape[:2]
    for i, s in enumerate(stats):
        fit_cx, fit_cy, fit_r = s["fit_cx"], s["fit_cy"], s["fit_r"]
        img = draw_true_circle(img, fit_cx, fit_cy, fit_r)

        # 最上行：原 CSV 標籤（若有）
        csv_lab = idx_to_label.get(i, None)
        # 第二行：x=像素直徑（整數像素）
        x_line = f"x={diam_px_list[i]}px"
        # 第三行：y′= a*x（用第一顆的單位）
        y_line = f"y'={yprime_list[i]:.3f} {unit0}".strip()

        # 以圓下方為基準，避免重疊：三行垂直往下排；若靠近底邊則改向上排
        base_y = int(round(fit_cy + fit_r)) + 6
        anchor = "top"
        # 簡單底邊檢查（估三行高度）：必要時改為自底往上
        font = cv2.FONT_HERSHEY_SIMPLEX
        size1, _ = cv2.getTextSize((csv_lab if csv_lab else ""), font, font_scale, thickness)
        size2, _ = cv2.getTextSize(x_line, font, font_scale, thickness)
        size3, _ = cv2.getTextSize(y_line, font, font_scale, thickness)

        h1 = size1[1] if csv_lab else 0
        h2 = size2[1]
        h3 = size3[1]
        total_h = h1 + h2 + h3 + 8  # 8 為兩個 vgap(4+4) 的近似
        if base_y + total_h > H - 2:
            base_y = int(round(fit_cy - fit_r)) - 6
            anchor = "bottom"

        lines = []
        if csv_lab:
            lines.append(csv_lab)
        lines.append(x_line)
        lines.append(y_line)
        _ = _put_multiline_text(
            img,
            base_xy=(int(round(fit_cx)), base_y),
            lines=lines,
            font_scale=font_scale,
            thickness=thickness,
            color=(0, 255, 0),
            vgap=4,
            anchor=anchor
        )

    return img, (row_idx, col_idx, R, C), a, diam_px_list, yprime_list, unit0