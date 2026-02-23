#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真圓擬合與真圓度計算模組
"""

import math
import numpy as np
import cv2
from scipy.optimize import minimize
# from sklearn.linear_model import RANSACRegressor  # 未使用，已注释


def fit_circle_min_enclosing(contour):
    """
    使用最小外接圓擬合圓形（原始方法）

    Args:
        contour: 輪廓點陣列

    Returns:
        tuple: (圓心x, 圓心y, 半徑) 或 None (如果擬合失敗)
    """
    if contour is None or len(contour) < 3:
        return None

    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        return None

    try:
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        return float(cx), float(cy), float(radius)
    except:
        return None


def fit_circle_least_squares(contour):
    """
    使用最小二乘法擬合圓形

    Args:
        contour: 輪廓點陣列

    Returns:
        tuple: (圓心x, 圓心y, 半徑) 或 None (如果擬合失敗)
    """
    if contour is None or len(contour) < 3:
        return None

    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        return None

    try:
        # 使用OpenCV的最小二乘法擬合圓
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        
        # 使用scipy優化進行精確擬合
        def circle_residuals(params, points):
            cx, cy, r = params
            distances = np.sqrt((points[:, 0] - cx)**2 + (points[:, 1] - cy)**2)
            return distances - r

        initial_guess = [cx, cy, radius]
        result = minimize(
            lambda params: np.sum(circle_residuals(params, points)**2),
            initial_guess,
            method='BFGS'
        )
        
        if result.success:
            return float(result.x[0]), float(result.x[1]), float(result.x[2])
        else:
            return float(cx), float(cy), float(radius)
    except:
        return None


def fit_circle_optimal(contour):
    """
    基於輪廓點的最佳擬合圓（使用幾何中心作為圓心）

    Args:
        contour: 輪廓點陣列

    Returns:
        tuple: (圓心x, 圓心y, 半徑) 或 None (如果擬合失敗)
    """
    if contour is None or len(contour) < 3:
        return None

    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        return None

    try:
        # 計算幾何中心
        cx = np.mean(points[:, 0])
        cy = np.mean(points[:, 1])
        
        # 計算到中心的距離
        distances = np.sqrt((points[:, 0] - cx)**2 + (points[:, 1] - cy)**2)
        
        # 使用平均半徑
        radius = np.mean(distances)
        
        return float(cx), float(cy), float(radius)
    except:
        return None




def fit_circle_hough(contour):
    """
    使用Hough變換擬合圓形

    Args:
        contour: 輪廓點陣列

    Returns:
        tuple: (圓心x, 圓心y, 半徑) 或 None (如果擬合失敗)
    """
    if contour is None or len(contour) < 3:
        return None

    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        return None

    try:
        # 創建二值圖像
        x_min, y_min = np.min(points, axis=0).astype(int)
        x_max, y_max = np.max(points, axis=0).astype(int)
        
        # 確保有足夠的空間
        width = max(x_max - x_min + 20, 50)
        height = max(y_max - y_min + 20, 50)
        
        img = np.zeros((height, width), dtype=np.uint8)
        
        # 將輪廓點繪製到圖像上
        for point in points:
            x, y = (point - [x_min, y_min]).astype(int)
            if 0 <= x < width and 0 <= y < height:
                img[y, x] = 255
        
        # 使用HoughCircles
        circles = cv2.HoughCircles(
            img, cv2.HOUGH_GRADIENT, 1, 20,
            param1=50, param2=30, minRadius=5, maxRadius=min(width, height)//2
        )
        
        if circles is not None and len(circles) > 0:
            # 選擇第一個檢測到的圓
            circle = circles[0][0]
            cx = circle[0] + x_min
            cy = circle[1] + y_min
            radius = circle[2]
            return float(cx), float(cy), float(radius)
        else:
            # 如果Hough變換失敗，回退到最小外接圓
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            return float(cx), float(cy), float(radius)
    except:
        return None


# 保持向後兼容性
def fit_circle_pratt(contour):
    """向後兼容的函數名，實際使用最小外接圓"""
    return fit_circle_min_enclosing(contour)


def compute_roundness_metrics(cnt: np.ndarray, fit_cx: float, fit_cy: float):
    """
    計算圓形輪廓的幾何真圓度相關指標：
    - r_max, r_min, r_mean：輪廓各點半徑的最大、最小、平均值
    - roundness_radial_def：半徑制真圓度 = (r_max - r_min) / 2
    - roundness_diameter_def：直徑制真圓度 = (最大直徑 - 最小直徑) / 2 = r_max - r_min

    Args:
        cnt: 輪廓點陣列
        fit_cx: 擬合圓心 x 坐標
        fit_cy: 擬合圓心 y 坐標

    Returns:
        dict: 包含各種真圓度指標的字典
    """
    pts = cnt.reshape(-1, 2).astype(np.float64)
    if pts.size == 0:
        return {
            "r_max": 0.0, "r_min": 0.0, "r_mean": 0.0,
            "roundness_radial_def": 0.0,
            "roundness_diameter_def": 0.0
        }

    dx = pts[:, 0] - fit_cx
    dy = pts[:, 1] - fit_cy
    radii = np.sqrt(dx * dx + dy * dy)

    r_max = float(np.max(radii))
    r_min = float(np.min(radii))
    r_mean = float(np.mean(radii))

    roundness_radial_def = (r_max/2 - r_min/2) / 2.0 
    roundness_diameter_def = (r_max - r_min) / 2.0   # 直徑制

    return {
        "r_max": r_max, "r_min": r_min, "r_mean": r_mean,
        "roundness_radial_def": roundness_radial_def,
        "roundness_diameter_def": roundness_diameter_def
    }


def contour_stats(cnt, fit_method="min_enclosing"):
    """
    計算輪廓的詳細統計資訊

    Args:
        cnt: 輪廓點陣列
        fit_method: 擬合方法 ("min_enclosing", "least_squares", "optimal", "ransac", "hough")

    Returns:
        dict: 包含輪廓統計資訊的字典，或 None (如果輪廓無效)
    """
    if cnt is None or len(cnt) == 0:
        return None

    M = cv2.moments(cnt)
    if abs(M["m00"]) < 1e-6:
        cx_m, cy_m = -1.0, -1.0
    else:
        cx_m = M["m10"] / M["m00"]
        cy_m = M["m01"] / M["m00"]

    area = cv2.contourArea(cnt)
    x, y, w, h = cv2.boundingRect(cnt)
    (enclose_cx, enclose_cy), enclose_r = cv2.minEnclosingCircle(cnt)

    # 根據指定方法進行擬合
    fit_functions = {
        "min_enclosing": fit_circle_min_enclosing,
        "least_squares": fit_circle_least_squares,
        "optimal": fit_circle_optimal,
        "hough": fit_circle_hough
    }
    
    fit_func = fit_functions.get(fit_method, fit_circle_min_enclosing)
    fit = fit_func(cnt)
    
    if fit is not None and len(fit) == 3:
        fit_cx, fit_cy, fit_r = fit
    else:
        fit_cx, fit_cy, fit_r = cx_m, cy_m, enclose_r

    r_metrics = compute_roundness_metrics(cnt, fit_cx, fit_cy)
    equiv_diam = 2.0 * math.sqrt(area / math.pi)

    return {
        "cx": cx_m, "cy": cy_m,
        "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
        "area": area,
        "equiv_diam": equiv_diam,
        "enclose_cx": enclose_cx, "enclose_cy": enclose_cy, "enclose_r": enclose_r,
        "enclose_diam": 2.0 * enclose_r,
        "fit_cx": fit_cx, "fit_cy": fit_cy, "fit_r": fit_r,
        "fit_diam": 2.0 * fit_r,
        "fit_method": fit_method,
        "r_max": r_metrics["r_max"],
        "r_min": r_metrics["r_min"],
        "r_mean": r_metrics["r_mean"],
        "roundness_radial_def": r_metrics["roundness_radial_def"],
        "roundness_diameter_def": r_metrics["roundness_diameter_def"],
        # 為了與原始程式碼相容，加入這些欄位
        "roundness_4pi": r_metrics["roundness_radial_def"],  # 暫時用半徑制
        "roundness_rms": 0.0,  # 預留
        "roundness_tir": r_metrics["roundness_diameter_def"]  # 使用直徑制
    }


def contour_stats_all_methods(cnt):
    """
    使用所有擬合方法計算輪廓統計資訊

    Args:
        cnt: 輪廓點陣列

    Returns:
        dict: 包含所有擬合方法結果的字典，或 None (如果輪廓無效)
    """
    if cnt is None or len(cnt) == 0:
        return None

    methods = ["min_enclosing", "least_squares", "optimal", "hough"]
    results = {}
    
    for method in methods:
        results[method] = contour_stats(cnt, method)
    
    return results


def filter_and_stats(contours, fit_method="min_enclosing"):
    """
    過濾輪廓並計算統計資訊

    Args:
        contours: 輪廓列表
        fit_method: 擬合方法 ("min_enclosing", "least_squares", "optimal", "ransac", "hough")

    Returns:
        tuple: (過濾後的輪廓列表, 統計資訊列表)
    """
    filtered, stats = [], []
    radii = []

    # 收集所有輪廓的半徑資訊
    for c in contours:
        (_, _), r = cv2.minEnclosingCircle(c)
        if r > 0:
            radii.append(r)

    med_r = float(np.median(radii)) if radii else 0.0
    area_min = math.pi * (max(med_r * 0.4, 2) ** 2)
    area_max = math.pi * (max(med_r * 1.8, 2) ** 2)

    # 過濾輪廓
    for c in contours:
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue

        roundness = (4.0 * math.pi * area) / (peri * peri)

        # 基本過濾條件
        if area < 20:
            continue
        if radii and not (area_min <= area <= area_max):
            continue
        if roundness < 0.5:
            continue

        filtered.append(c)
        stats.append(contour_stats(c, fit_method))

    return filtered, stats


def filter_and_stats_all_methods(contours):
    """
    過濾輪廓並使用所有擬合方法計算統計資訊

    Args:
        contours: 輪廓列表

    Returns:
        tuple: (過濾後的輪廓列表, 所有方法的統計資訊字典)
    """
    filtered, stats_all = [], {}
    radii = []

    # 收集所有輪廓的半徑資訊
    for c in contours:
        (_, _), r = cv2.minEnclosingCircle(c)
        if r > 0:
            radii.append(r)

    med_r = float(np.median(radii)) if radii else 0.0
    area_min = math.pi * (max(med_r * 0.4, 2) ** 2)
    area_max = math.pi * (max(med_r * 1.8, 2) ** 2)

    methods = ["min_enclosing", "least_squares", "optimal", "hough"]
    for method in methods:
        stats_all[method] = []

    # 過濾輪廓
    for c in contours:
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue

        roundness = (4.0 * math.pi * area) / (peri * peri)

        # 基本過濾條件
        if area < 20:
            continue
        if radii and not (area_min <= area <= area_max):
            continue
        if roundness < 0.5:
            continue

        filtered.append(c)

        # 為每種方法計算統計資訊
        for method in methods:
            stats_all[method].append(contour_stats(c, method))

    return filtered, stats_all


# =========================
# 異常孔洞檢測功能
# =========================
def get_anomaly_hole_params():
    """取得異常孔洞檢測參數"""
    try:
        from config import ANOMALY_HOLE_PARAMS
        return ANOMALY_HOLE_PARAMS
    except ImportError:
        return dict(
            min_circularity=0.65,
            area_ratio_min=0.5,
            area_ratio_max=1.8,
            max_aspect_ratio=1.5,
            max_roundness_tir=5.0
        )


def compute_circularity(contour):
    """
    計算輪廓的圓度（使用4πA/P²公式）

    Args:
        contour: 輪廓點陣列

    Returns:
        float: 圓度值（0-1，1為完美圓形）
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 1e-6:
        return 0.0

    circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
    return min(circularity, 1.0)  # 限制在0-1範圍


def is_anomaly_hole(stats_dict, median_area: float = None):
    """
    判斷孔洞是否異常

    Args:
        stats_dict: contour_stats()返回的統計資訊字典
        median_area: 所有孔洞的中位數面積（用於相對比較）

    Returns:
        tuple: (是否異常, 異常原因列表)
    """
    if stats_dict is None:
        return True, ["無效輪廓"]

    _PARAMS = get_anomaly_hole_params()
    anomalies = []

    # 1. 檢查面積（相對於中位數）
    if median_area is not None and median_area > 0:
        area_ratio = stats_dict["area"] / median_area

        if area_ratio < _PARAMS["area_ratio_min"]:
            anomalies.append(f"面積過小({area_ratio:.2f}x中位數)")
        elif area_ratio > _PARAMS["area_ratio_max"]:
            anomalies.append(f"面積過大({area_ratio:.2f}x中位數)")

    # 2. 檢查長寬比（bbox）
    w = stats_dict["bbox_w"]
    h = stats_dict["bbox_h"]
    aspect_ratio = max(w, h) / max(min(w, h), 1e-6)

    if aspect_ratio > _PARAMS["max_aspect_ratio"]:
        anomalies.append(f"長寬比異常({aspect_ratio:.2f})")

    # 3. 檢查真圓度（TIR - Total Indicator Reading）
    roundness_tir = stats_dict.get("roundness_diameter_def", 0.0)
    if roundness_tir > _PARAMS["max_roundness_tir"]:
        anomalies.append(f"真圓度超標(TIR={roundness_tir:.2f}px)")

    # 4. 檢查圓度（需要從原始輪廓計算，這裡用面積和等效直徑估算）
    # 更準確的方法是傳入原始contour
    # 這裡用簡化版本：使用r_max, r_min來估算circularity
    r_max = stats_dict.get("r_max", 0)
    r_min = stats_dict.get("r_min", 0)

    if r_max > 0:
        # 簡化的circularity估算
        estimated_circularity = (r_min / r_max) if r_max > 0 else 0

        if estimated_circularity < _PARAMS["min_circularity"]:
            anomalies.append(f"圓度不足({estimated_circularity:.3f})")

    # 判斷是否異常
    is_anomaly = len(anomalies) > 0

    return is_anomaly, anomalies


def classify_holes(contours, stats_list):
    """
    對所有孔洞進行分類，區分正常和異常孔洞

    Args:
        contours: 輪廓列表
        stats_list: 統計資訊列表（由filter_and_stats生成）

    Returns:
        dict: 包含分類結果的字典
            - normal_indices: 正常孔洞的索引列表
            - anomaly_indices: 異常孔洞的索引列表
            - anomaly_details: 異常孔洞的詳細資訊列表
    """
    if not stats_list:
        return {
            "normal_indices": [],
            "anomaly_indices": [],
            "anomaly_details": []
        }

    # 計算中位數面積
    areas = [s["area"] for s in stats_list if s is not None]
    median_area = float(np.median(areas)) if areas else None

    normal_indices = []
    anomaly_indices = []
    anomaly_details = []

    for i, (contour, stats) in enumerate(zip(contours, stats_list)):
        if stats is None:
            anomaly_indices.append(i)
            anomaly_details.append({
                "index": i,
                "reasons": ["無效統計資訊"]
            })
            continue

        # 更準確的circularity計算
        circularity = compute_circularity(contour)
        stats["circularity"] = circularity  # 添加到stats中

        # 判斷是否異常
        is_anomaly, reasons = is_anomaly_hole(stats, median_area)

        if is_anomaly:
            anomaly_indices.append(i)
            anomaly_details.append({
                "index": i,
                "stats": stats,
                "circularity": circularity,
                "reasons": reasons
            })
        else:
            normal_indices.append(i)

    return {
        "normal_indices": normal_indices,
        "anomaly_indices": anomaly_indices,
        "anomaly_details": anomaly_details,
        "median_area": median_area
    }