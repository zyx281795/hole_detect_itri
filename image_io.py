#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
圖像讀取與預處理模組
"""

import numpy as np
import cv2
from pathlib import Path


def read_gray(path: str) -> np.ndarray:
    """
    讀取圖像並轉換為灰階

    Args:
        path: 圖像檔案路徑

    Returns:
        灰階圖像 (uint8)

    Raises:
        FileNotFoundError: 如果檔案不存在或無法讀取
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")

    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    if gray.dtype != np.uint8:
        gmin, gmax = np.min(gray), np.max(gray)
        gray8 = ((gray - gmin) / (gmax - gmin) * 255.0).astype(np.uint8) if gmax > gmin else np.zeros_like(gray, dtype=np.uint8)
        return gray8

    return gray


def post_clean(mask: np.ndarray) -> np.ndarray:
    """
    形態學後處理清理二值化遮罩

    Args:
        mask: 二值化遮罩

    Returns:
        清理後的遮罩
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask