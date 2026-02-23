#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
孔洞檢測套件初始化檔案
"""

from .image_io import read_gray, post_clean
from .detection_methods import (
    auto_polarity, detect_otsu_gauss, detect_adaptive, detect_anomaly,
    detect_otsu_gauss_enhanced, detect_otsu_gauss_with_anomaly_detection,
    detect_hough_circles, detect_otsu_components, detect_smart,
    background_correction, contrast_stretch,
    create_blob_detector, morphology_clean,
    analyze_image_characteristics, select_detection_method
)
from .circle_analysis import (
    contour_stats, filter_and_stats, compute_roundness_metrics, fit_circle_pratt,
    compute_circularity, is_anomaly_hole, classify_holes
)
from .visualization import draw_overlay, draw_true_circle, annotate_and_compute
from .grid_layout import assign_grid, order_indices_lr_then_tb, load_measure_labels, save_csv
from .config import *

__all__ = [
    # 圖像讀取
    'read_gray', 'post_clean',

    # 檢測方法
    'auto_polarity', 'detect_otsu_gauss', 'detect_adaptive', 'detect_anomaly',
    'detect_otsu_gauss_enhanced',  # 增強版檢測（含背景校正）
    'detect_otsu_gauss_with_anomaly_detection',  # 增強版檢測+異常分類
    'detect_hough_circles',  # HoughCircles圓形檢測（testbygpt.py方法）
    'detect_otsu_components',  # Otsu+連通元件檢測（b.py方法 - 適合噪點多的圖像）
    'detect_smart',  # 智能檢測（自動選擇最佳方法
    'analyze_image_characteristics', 'select_detection_method',  # 智能檢測輔助函數

    # 背景校正與預處理
    'background_correction', 'contrast_stretch', 'morphology_clean', 'create_blob_detector',

    # 圓形分析
    'contour_stats', 'filter_and_stats', 'compute_roundness_metrics', 'fit_circle_pratt',

    # 異常孔洞檢測
    'compute_circularity', 'is_anomaly_hole', 'classify_holes',

    # 視覺化
    'draw_overlay', 'draw_true_circle', 'annotate_and_compute',

    # 網格排列與CSV
    'assign_grid', 'order_indices_lr_then_tb', 'load_measure_labels', 'save_csv',

    # 配置
    'IMAGE_PATH', 'OUTDIR', 'BATCH_DIR', 'BATCH_GLOB', 'CSV_MEAS_PATH',
    'GRID_ROWS', 'GRID_COLS', 'FONT_SCALE', 'THICKNESS', 'DETECT_METHOD',
    'OUTPUT_SUBDIR_BY_METHOD', 'ANOMALY_PARAMS', 'BACKGROUND_CORRECTION_PARAMS',
    'BLOB_DETECTOR_PARAMS', 'ANOMALY_HOLE_PARAMS', 'HOUGH_CIRCLES_PARAMS',
    'OTSU_COMPONENTS_PARAMS', 'SMART_DETECTION_PARAMS'
]