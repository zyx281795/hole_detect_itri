#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三種孔洞檢測方法模組
"""

import math
import numpy as np
import cv2
from image_io import post_clean


def roundness_score(contours):
    """
    計算輪廓的圓度分數

    Args:
        contours: 輪廓列表

    Returns:
        tuple: (平均圓度分數, 有效輪廓數量)
    """
    scores = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri <= 1e-6:
            continue
        r = (4.0 * math.pi * area) / (peri * peri)
        if area < 30:
            continue
        scores.append(r)
    if not scores:
        return 0.0, 0
    return float(np.mean(scores)), len(scores)


def find_holes(mask: np.ndarray):
    """
    在二值化遮罩中尋找孔洞輪廓

    Args:
        mask: 二值化遮罩

    Returns:
        輪廓列表
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return contours


# ========================
# 方法A: Otsu + Gaussian
# ========================
def _threshold_and_clean_otsu(gray: np.ndarray, invert: bool = False) -> np.ndarray:
    """
    使用 Otsu 閾值法進行二值化並清理

    Args:
        gray: 灰階圖像
        invert: 是否反轉結果

    Returns:
        清理後的二值化遮罩
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert:
        th = cv2.bitwise_not(th)
    return post_clean(th)


def detect_otsu_gauss(gray: np.ndarray):
    """
    使用 Otsu + Gaussian 方法檢測孔洞

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (最佳遮罩, 輪廓列表, 是否為反轉極性)
    """
    mask1 = _threshold_and_clean_otsu(gray, invert=False)
    c1 = find_holes(mask1)
    s1, n1 = roundness_score(c1)

    mask2 = _threshold_and_clean_otsu(gray, invert=True)
    c2 = find_holes(mask2)
    s2, n2 = roundness_score(c2)

    if s2 > s1 + 1e-6:
        return mask2, c2, True
    if s1 > s2 + 1e-6:
        return mask1, c1, False
    return (mask2, c2, True) if n2 > n1 else (mask1, c1, False)


# ========================
# 方法B: 自適應閾值
# ========================
def _threshold_and_clean_adaptive(gray: np.ndarray, invert: bool = False,
                                  block_size: int = 35, C: int = 5) -> np.ndarray:
    """
    使用自適應閾值法進行二值化並清理

    Args:
        gray: 灰階圖像
        invert: 是否反轉結果
        block_size: 適應性閾值的區塊大小
        C: 適應性閾值的常數

    Returns:
        清理後的二值化遮罩
    """
    th = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size, C
    )
    if invert:
        th = cv2.bitwise_not(th)
    return post_clean(th)


def detect_adaptive(gray: np.ndarray):
    """
    使用自適應閾值方法檢測孔洞

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (最佳遮罩, 輪廓列表, 是否為反轉極性)
    """
    m1 = _threshold_and_clean_adaptive(gray, invert=False)
    c1 = find_holes(m1)
    s1, n1 = roundness_score(c1)

    m2 = _threshold_and_clean_adaptive(gray, invert=True)
    c2 = find_holes(m2)
    s2, n2 = roundness_score(c2)

    if s2 > s1 + 1e-6:
        return m2, c2, True
    if s1 > s2 + 1e-6:
        return m1, c1, False
    return (m2, c2, True) if n2 > n1 else (m1, c1, False)


# ========================
# 方法C: Anomaly Detection
# ========================
def get_anomaly_params():
    """取得異常檢測參數"""
    try:
        from config import ANOMALY_PARAMS
        return ANOMALY_PARAMS
    except ImportError:
        return dict(
            bg_ksize=31,
            dog_enable=True,
            dog_sigma_small=1.2,
            dog_sigma_large=2.4,
            z_thresh=3.5,
            min_keep_area=20
        )


def _robust_z(mask_like: np.ndarray) -> np.ndarray:
    """
    計算 Robust Z-score

    Args:
        mask_like: 輸入陣列

    Returns:
        Z-score 陣列
    """
    x = mask_like.astype(np.float32)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-9 else 1.0
    z = np.abs(x - med) / scale
    return z


def _difference_of_gaussians(img: np.ndarray, s1: float, s2: float) -> np.ndarray:
    """
    計算 Difference of Gaussians (DoG)

    Args:
        img: 輸入圖像
        s1: 第一個高斯核的標準差
        s2: 第二個高斯核的標準差

    Returns:
        DoG 結果
    """
    g1 = cv2.GaussianBlur(img, (0, 0), s1)
    g2 = cv2.GaussianBlur(img, (0, 0), s2)
    dog = cv2.subtract(g1, g2)
    return dog


def detect_anomaly(gray: np.ndarray):
    """
    使用異常檢測方法檢測孔洞

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (遮罩, 輪廓列表, 極性固定為True)
    """
    _ANO = get_anomaly_params()

    g8 = gray if gray.dtype == np.uint8 else cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bg = cv2.medianBlur(g8, ksize=_ANO["bg_ksize"])
    resid = cv2.absdiff(g8, bg)

    if _ANO["dog_enable"]:
        dog = _difference_of_gaussians(g8, _ANO["dog_sigma_small"], _ANO["dog_sigma_large"]).astype(np.float32)
        dog = np.abs(dog)
        dog = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX)
        resid = np.maximum(resid.astype(np.float32), dog).astype(np.uint8)

    z = _robust_z(resid)
    mask = (z >= _ANO["z_thresh"]).astype(np.uint8) * 255
    mask = post_clean(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    keep = np.zeros_like(mask)
    for c in contours:
        if cv2.contourArea(c) >= _ANO["min_keep_area"]:
            cv2.drawContours(keep, [c], -1, 255, -1)

    mask = keep
    contours = find_holes(mask)
    return mask, contours, True


# ========================
# 方法D: Otsu + Gaussian + 背景校正（增強版）
# ========================
def get_background_correction_params():
    """取得背景校正參數"""
    try:
        from config import BACKGROUND_CORRECTION_PARAMS
        return BACKGROUND_CORRECTION_PARAMS
    except ImportError:
        return dict(
            bg_blur_ksize=101,
            enable_contrast_stretch=True,
            contrast_percentile_low=2,
            contrast_percentile_high=98,
            otsu_blur_ksize=5,
            morph_kernel_size=5,
            morph_open_iterations=1,
            morph_close_iterations=2
        )


def get_blob_detector_params():
    """取得SimpleBlobDetector參數"""
    try:
        from config import BLOB_DETECTOR_PARAMS
        return BLOB_DETECTOR_PARAMS
    except ImportError:
        return dict(
            filterByColor=True,
            blobColor=255,
            filterByArea=True,
            minArea=50,
            maxArea=10000,
            filterByCircularity=True,
            minCircularity=0.7,
            filterByConvexity=True,
            minConvexity=0.8,
            filterByInertia=True,
            minInertiaRatio=0.5
        )


def background_correction(gray: np.ndarray, ksize: int = 101) -> np.ndarray:
    """
    背景校正：用大的高斯模糊估計背景亮度，然後從原圖中減去

    Args:
        gray: 灰階圖像
        ksize: 高斯模糊核大小（必須是奇數）

    Returns:
        背景校正後的圖像
    """
    # 確保ksize是奇數
    if ksize % 2 == 0:
        ksize += 1

    # 估計背景
    background = cv2.GaussianBlur(gray, (ksize, ksize), 0)

    # 從原圖減去背景（使用cv2.subtract避免溢位）
    corrected = cv2.subtract(gray, background)

    # 也可以用反向：cv2.subtract(background, gray) 視情況而定
    # 這裡假設孔洞比背景暗，所以用 gray - background

    return corrected


def contrast_stretch(img: np.ndarray, low_percentile: float = 2, high_percentile: float = 98) -> np.ndarray:
    """
    對比拉伸：將圖像的亮度範圍拉伸到0-255

    Args:
        img: 輸入圖像
        low_percentile: 低百分位數（0-100）
        high_percentile: 高百分位數（0-100）

    Returns:
        對比拉伸後的圖像
    """
    # 計算百分位數
    p_low = np.percentile(img, low_percentile)
    p_high = np.percentile(img, high_percentile)

    # 避免除以零
    if p_high - p_low < 1e-6:
        return img

    # 拉伸對比
    stretched = np.clip((img - p_low) / (p_high - p_low) * 255, 0, 255).astype(np.uint8)

    return stretched


def create_blob_detector(params: dict) -> cv2.SimpleBlobDetector:
    """
    創建SimpleBlobDetector

    Args:
        params: blob檢測參數字典

    Returns:
        SimpleBlobDetector對象
    """
    # 創建SimpleBlobDetector參數對象
    blob_params = cv2.SimpleBlobDetector_Params()

    # 設置參數
    if "filterByColor" in params:
        blob_params.filterByColor = params["filterByColor"]
    if "blobColor" in params:
        blob_params.blobColor = params["blobColor"]

    if "filterByArea" in params:
        blob_params.filterByArea = params["filterByArea"]
    if "minArea" in params:
        blob_params.minArea = params["minArea"]
    if "maxArea" in params:
        blob_params.maxArea = params["maxArea"]

    if "filterByCircularity" in params:
        blob_params.filterByCircularity = params["filterByCircularity"]
    if "minCircularity" in params:
        blob_params.minCircularity = params["minCircularity"]

    if "filterByConvexity" in params:
        blob_params.filterByConvexity = params["filterByConvexity"]
    if "minConvexity" in params:
        blob_params.minConvexity = params["minConvexity"]

    if "filterByInertia" in params:
        blob_params.filterByInertia = params["filterByInertia"]
    if "minInertiaRatio" in params:
        blob_params.minInertiaRatio = params["minInertiaRatio"]

    # 創建檢測器
    detector = cv2.SimpleBlobDetector_create(blob_params)

    return detector


def morphology_clean(mask: np.ndarray, kernel_size: int = 5,
                     open_iters: int = 1, close_iters: int = 2) -> np.ndarray:
    """
    形態學運算清理遮罩

    Args:
        mask: 二值化遮罩
        kernel_size: 核大小
        open_iters: 開運算迭代次數
        close_iters: 閉運算迭代次數

    Returns:
        清理後的遮罩
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # 開運算：去除小雜點
    if open_iters > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iters)

    # 閉運算：填充孔洞輪廓，讓輪廓更乾淨
    if close_iters > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iters)

    return mask


def detect_otsu_gauss_enhanced(gray: np.ndarray, use_blob_detector: bool = True):
    """
    使用增強版 Otsu + Gaussian 方法檢測孔洞
    包含背景校正、對比拉伸、形態學運算和可選的SimpleBlobDetector

    Args:
        gray: 灰階圖像
        use_blob_detector: 是否使用SimpleBlobDetector（推薦用於圓形檢測）

    Returns:
        tuple: (最佳遮罩, 輪廓列表, 是否為反轉極性)
    """
    _BG = get_background_correction_params()

    # 步驟1: 背景校正
    corrected = background_correction(gray, ksize=_BG["bg_blur_ksize"])

    # 步驟2: 對比拉伸（可選）
    if _BG["enable_contrast_stretch"]:
        corrected = contrast_stretch(
            corrected,
            low_percentile=_BG["contrast_percentile_low"],
            high_percentile=_BG["contrast_percentile_high"]
        )

    # 步驟3: 高斯模糊
    blur = cv2.GaussianBlur(corrected, (_BG["otsu_blur_ksize"], _BG["otsu_blur_ksize"]), 0)

    # 步驟4: Otsu二值化（嘗試兩種極性）
    _, th1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, th2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 步驟5: 形態學運算清理
    mask1 = morphology_clean(
        th1,
        kernel_size=_BG["morph_kernel_size"],
        open_iters=_BG["morph_open_iterations"],
        close_iters=_BG["morph_close_iterations"]
    )
    mask2 = morphology_clean(
        th2,
        kernel_size=_BG["morph_kernel_size"],
        open_iters=_BG["morph_open_iterations"],
        close_iters=_BG["morph_close_iterations"]
    )

    # 步驟6: 使用SimpleBlobDetector或輪廓檢測
    if use_blob_detector:
        _BLOB = get_blob_detector_params()
        detector = create_blob_detector(_BLOB)

        # 檢測blob
        keypoints1 = detector.detect(mask1)
        keypoints2 = detector.detect(mask2)

        # 從keypoints創建輪廓（用於後續分析）
        c1 = _keypoints_to_contours(keypoints1, mask1)
        c2 = _keypoints_to_contours(keypoints2, mask2)
    else:
        # 傳統輪廓檢測
        c1 = find_holes(mask1)
        c2 = find_holes(mask2)

    # 步驟7: 評估兩種極性並選擇最佳結果
    s1, n1 = roundness_score(c1)
    s2, n2 = roundness_score(c2)

    if s2 > s1 + 1e-6:
        return mask2, c2, True
    if s1 > s2 + 1e-6:
        return mask1, c1, False
    return (mask2, c2, True) if n2 > n1 else (mask1, c1, False)


def _keypoints_to_contours(keypoints, mask: np.ndarray):
    """
    將SimpleBlobDetector的keypoints轉換為輪廓列表

    Args:
        keypoints: SimpleBlobDetector檢測到的關鍵點列表
        mask: 二值化遮罩

    Returns:
        輪廓列表
    """
    if not keypoints:
        return []

    contours = []
    temp_mask = np.zeros_like(mask)

    for kp in keypoints:
        # 在關鍵點位置創建圓形遮罩
        x, y = int(kp.pt[0]), int(kp.pt[1])
        radius = int(kp.size / 2)

        # 創建臨時遮罩
        temp = np.zeros_like(mask)
        cv2.circle(temp, (x, y), radius, 255, -1)

        # 與原始遮罩取交集，獲取實際輪廓
        intersection = cv2.bitwise_and(mask, temp)

        # 找到交集的輪廓
        cnts, _ = cv2.findContours(intersection, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if cnts:
            # 選擇最大的輪廓（通常是孔洞本身）
            largest = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(largest) > 20:  # 過濾太小的輪廓
                contours.append(largest)

    return contours


def detect_otsu_gauss_with_anomaly_detection(gray: np.ndarray):
    """
    使用增強版 Otsu + Gaussian + 背景校正 + 自定義異常檢測
    不使用SimpleBlobDetector的嚴格過濾，而是保留所有候選孔洞，然後用統計方法分類異常

    這個方法的優勢：
    1. 保留所有候選孔洞（包括異常的）
    2. 使用統計方法（2σ規則）識別異常
    3. 基於circularity和area進行異常判定

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (遮罩, 輪廓列表, 極性, 異常資訊字典)
               異常資訊字典包含: {'normal_indices', 'anomaly_indices', 'anomaly_details'}
    """
    # 使用背景校正但不用SimpleBlobDetector的嚴格過濾
    mask, contours, polarity = detect_otsu_gauss_enhanced(gray, use_blob_detector=False)

    if len(contours) == 0:
        return mask, contours, polarity, {
            'normal_indices': [],
            'anomaly_indices': [],
            'anomaly_details': []
        }

    # 過濾太小的噪點（面積<20）
    filtered_contours = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= 20:
            filtered_contours.append(cnt)

    if len(filtered_contours) == 0:
        return mask, [], polarity, {
            'normal_indices': [],
            'anomaly_indices': [],
            'anomaly_details': []
        }

    # 分析所有候選孔洞
    hole_data = []
    for i, contour in enumerate(filtered_contours):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = (4.0 * math.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0

        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / max(min(w, h), 1e-6)

        hole_data.append({
            'index': i,
            'area': area,
            'circularity': circularity,
            'aspect_ratio': aspect_ratio,
            'contour': contour
        })

    # 計算面積統計（使用2σ規則）
    areas = [h['area'] for h in hole_data]
    mean_area = float(np.mean(areas))
    std_area = float(np.std(areas))
    area_lower = mean_area - 2 * std_area
    area_upper = mean_area + 2 * std_area
    median_area = float(np.median(areas))

    # 異常檢測閾值
    circ_threshold = 0.75
    area_ratio_min = 0.6
    area_ratio_max = 1.5
    aspect_ratio_max = 1.4

    normal_indices = []
    anomaly_indices = []
    anomaly_details = []

    for h in hole_data:
        area_ratio = h['area'] / median_area
        reasons = []
        is_anomaly = False

        # 檢查圓度
        if h['circularity'] < circ_threshold:
            is_anomaly = True
            reasons.append(f"圓度不足({h['circularity']:.4f})")

        # 檢查面積（統計方法）
        if h['area'] < area_lower:
            is_anomaly = True
            reasons.append(f"面積過小({h['area']:.1f}px²)")
        elif h['area'] > area_upper:
            is_anomaly = True
            reasons.append(f"面積過大({h['area']:.1f}px²)")

        # 檢查面積比
        if area_ratio < area_ratio_min:
            if not any('面積過小' in r for r in reasons):
                is_anomaly = True
                reasons.append(f"面積比過小({area_ratio:.3f}x)")
        elif area_ratio > area_ratio_max:
            if not any('面積過大' in r for r in reasons):
                is_anomaly = True
                reasons.append(f"面積比過大({area_ratio:.3f}x)")

        # 檢查長寬比
        if h['aspect_ratio'] > aspect_ratio_max:
            is_anomaly = True
            reasons.append(f"長寬比異常({h['aspect_ratio']:.3f})")

        if is_anomaly:
            anomaly_indices.append(h['index'])
            anomaly_details.append({
                'index': h['index'],
                'area': h['area'],
                'circularity': h['circularity'],
                'aspect_ratio': h['aspect_ratio'],
                'area_ratio': area_ratio,
                'reasons': reasons
            })
        else:
            normal_indices.append(h['index'])

    anomaly_info = {
        'normal_indices': normal_indices,
        'anomaly_indices': anomaly_indices,
        'anomaly_details': anomaly_details,
        'median_area': median_area,
        'mean_area': mean_area,
        'std_area': std_area
    }

    return mask, filtered_contours, polarity, anomaly_info


# ========================
# 方法E: HoughCircles 圓形檢測
# ========================
def get_hough_circles_params():
    """取得HoughCircles檢測參數"""
    try:
        from config import HOUGH_CIRCLES_PARAMS
        return HOUGH_CIRCLES_PARAMS
    except ImportError:
        return dict(
            dp=1.2,
            min_dist=70,
            min_radius=10,
            max_radius=15,
            canny_high=50,
            acc_thresh=18,
            gaussian_ksize=5,
            gaussian_sigma=1.5
        )


def detect_hough_circles(gray: np.ndarray):
    """
    使用 HoughCircles 檢測圓形孔洞
    專門檢測內圈黑色圓孔，不會把外圈雜質當成圓

    1. 直接檢測圓形，不需要二值化
    2. 對光照不均勻和雜質有較好的抵抗力
    3. 專門針對規則圓形孔洞設計
    4. 參數可調，適應不同尺寸的孔洞

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (遮罩, 輪廓列表, 極性=False)
    """
    _HC = get_hough_circles_params()

    # 輕微模糊，穩定邊緣但不要抹掉內圈
    ksize = _HC["gaussian_ksize"]
    if ksize % 2 == 0:
        ksize += 1  # 確保是奇數
    blur = cv2.GaussianBlur(gray, (ksize, ksize), _HC["gaussian_sigma"])

    # HoughCircles 檢測
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=_HC["dp"],
        minDist=_HC["min_dist"],
        param1=_HC["canny_high"],
        param2=_HC["acc_thresh"],
        minRadius=_HC["min_radius"],
        maxRadius=_HC["max_radius"]
    )

    # 創建遮罩和輪廓列表
    mask = np.zeros_like(gray)
    contours = []

    if circles is not None:
        circles = np.uint16(np.around(circles[0]))

        for (x, y, r) in circles:
            # 在遮罩上繪製實心圓
            cv2.circle(mask, (x, y), r, 255, -1)

            # 創建對應的輪廓（用於後續的contour_stats分析）
            # 生成圓形輪廓點
            num_points = max(int(2 * math.pi * r), 8)  # 至少8個點
            angles = np.linspace(0, 2 * math.pi, num_points, endpoint=False)
            contour_points = np.array([
                [int(x + r * np.cos(angle)), int(y + r * np.sin(angle))]
                for angle in angles
            ], dtype=np.int32)

            # 將點陣列reshape為OpenCV contour格式
            contour = contour_points.reshape((-1, 1, 2))
            contours.append(contour)

    # HoughCircles 不需要極性判斷，固定返回False
    polarity = False

    return mask, contours, polarity


def detect_hough_circles_multi_pass(gray: np.ndarray):
    """
    使用多參數集的 HoughCircles 檢測（增強版）
    針對難檢測的圖像，使用多組參數進行檢測並合併結果

    策略：
    1. 檢測圖像類型（暗圖 vs 亮圖）
    2. 暗圖：反轉圖像後檢測（黃色孔洞變黑色）
    3. 多次檢測並合併結果

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (遮罩, 輪廓列表, 極性=False)
    """
    _HC = get_hough_circles_params()

    # 判斷是否為暗圖
    mean_brightness = np.mean(gray)
    is_dark_image = mean_brightness < 50

    # 對暗圖進行反轉處理
    if is_dark_image:
        # 暗圖：黑背景+亮色孔洞 → 反轉為白背景+黑色孔洞
        processed = cv2.bitwise_not(gray)
    else:
        processed = gray

    ksize = _HC["gaussian_ksize"]
    if ksize % 2 == 0:
        ksize += 1
    blur = cv2.GaussianBlur(processed, (ksize, ksize), _HC["gaussian_sigma"])

    all_circles = []

    # 根據圖像類型調整參數
    if is_dark_image:
        # 暗圖參數：更敏感的檢測
        param_sets = [
            {'param1': 35, 'param2': 14, 'min_dist': _HC["min_dist"]},
            {'param1': 28, 'param2': 11, 'min_dist': _HC["min_dist"]},
            {'param1': 22, 'param2': 9, 'min_dist': int(_HC["min_dist"] * 0.9)},
        ]
    else:
        # 亮圖參數：較保守，避免過度檢測
        param_sets = [
            {'param1': _HC["canny_high"], 'param2': _HC["acc_thresh"], 'min_dist': _HC["min_dist"]},
            {'param1': max(28, _HC["canny_high"] - 5), 'param2': max(11, _HC["acc_thresh"] - 2), 'min_dist': _HC["min_dist"]},
        ]

    # 多次檢測
    for i, params in enumerate(param_sets):
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=_HC["dp"],
            minDist=params['min_dist'],
            param1=params['param1'],
            param2=params['param2'],
            minRadius=_HC["min_radius"],
            maxRadius=_HC["max_radius"]
        )

        if circles is not None:
            all_circles.extend(circles[0])

        # 去重後檢查數量（避免過早停止）
        if len(all_circles) > 0:
            temp_unique = _remove_duplicate_circles(np.array(all_circles), min_dist=_HC["min_dist"] * 0.5)
            unique_count = len(temp_unique)

            # 如果已經檢測到足夠的孔洞，停止
            if unique_count >= 25:
                break

    # 如果檢測不足且是亮圖，使用稍微更敏感的參數再試一次
    if len(all_circles) > 0:
        temp_unique = _remove_duplicate_circles(np.array(all_circles), min_dist=_HC["min_dist"] * 0.5)
        unique_count = len(temp_unique)
    else:
        unique_count = 0

    if unique_count < 23 and not is_dark_image:
        circles_extra = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=_HC["dp"],
            minDist=max(25, int(_HC["min_dist"] * 0.85)),
            param1=22,
            param2=9,
            minRadius=_HC["min_radius"],
            maxRadius=_HC["max_radius"]
        )

        if circles_extra is not None:
            all_circles.extend(circles_extra[0])

    # 去除重複檢測
    if len(all_circles) > 0:
        all_circles = np.array(all_circles)
        unique_circles = _remove_duplicate_circles(all_circles, min_dist=_HC["min_dist"] * 0.5)
    else:
        unique_circles = []

    # 動態質量過濾：根據檢測數量調整過濾嚴格程度
    if len(unique_circles) > 0:
        # 根據檢測數量決定是否需要過濾
        if len(unique_circles) > 30:
            # 過度檢測，使用嚴格過濾
            unique_circles = _filter_circles_by_quality(processed, unique_circles, is_dark_image, strict=True)
        elif len(unique_circles) > 27:
            # 輕微過度，使用中等過濾
            unique_circles = _filter_circles_by_quality(processed, unique_circles, is_dark_image, strict=False)
        # 如果檢測數量正常或不足，不使用質量過濾

    # 創建遮罩和輪廓列表
    mask = np.zeros_like(gray)
    contours = []

    for (x, y, r) in unique_circles:
        x, y, r = int(x), int(y), int(r)
        cv2.circle(mask, (x, y), r, 255, -1)

        num_points = max(int(2 * math.pi * r), 8)
        angles = np.linspace(0, 2 * math.pi, num_points, endpoint=False)
        contour_points = np.array([
            [int(x + r * np.cos(angle)), int(y + r * np.sin(angle))]
            for angle in angles
        ], dtype=np.int32)

        contour = contour_points.reshape((-1, 1, 2))
        contours.append(contour)

    return mask, contours, False


def _filter_circles_by_quality(gray: np.ndarray, circles, is_dark_image: bool = False, strict: bool = False):
    """
    基於圓形質量過濾檢測結果

    Args:
        gray: 灰階圖像（已處理/反轉）
        circles: 圓列表 [[x, y, r], ...]
        is_dark_image: 是否為暗圖
        strict: 是否使用嚴格過濾

    Returns:
        過濾後的圓列表
    """
    if len(circles) == 0:
        return circles

    filtered = []
    h, w = gray.shape

    for x, y, r in circles:
        x, y, r = int(x), int(y), int(r)

        # 跳過邊界外的圓
        if x - r < 0 or x + r >= w or y - r < 0 or y + r >= h:
            continue

        # 提取圓形區域
        mask_circle = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask_circle, (x, y), r, 255, -1)

        # 計算圓內的平均亮度和標準差
        circle_pixels = gray[mask_circle == 255]

        if len(circle_pixels) == 0:
            continue

        mean_val = np.mean(circle_pixels)
        std_val = np.std(circle_pixels)

        # 過濾條件（根據嚴格程度調整）
        if strict:
            # 嚴格模式：用於過度檢測的情況
            if mean_val > 190:
                # 太亮，不是孔洞
                continue
            if std_val > 40 and mean_val > 130:
                # 白環或邊緣
                continue
            filtered.append([x, y, r])
        else:
            # 寬鬆模式：只過濾明顯的誤檢
            if mean_val > 210:
                # 純白區域
                continue
            if std_val > 50 and mean_val > 150:
                # 明顯的白環
                continue
            filtered.append([x, y, r])

    return np.array(filtered) if filtered else np.array([])


def _remove_duplicate_circles(circles, min_dist):
    """
    去除重複檢測的圓（基於圓心距離）

    Args:
        circles: 圓的陣列 [[x, y, r], ...]
        min_dist: 最小距離閾值

    Returns:
        去重後的圓列表
    """
    if len(circles) == 0:
        return []

    # 按累加器得分排序（如果有的話）或按半徑排序（較大的圓優先）
    circles = sorted(circles, key=lambda c: c[2], reverse=True)

    unique = []
    for circle in circles:
        x, y, r = circle
        is_duplicate = False

        for ux, uy, ur in unique:
            dist = np.sqrt((x - ux)**2 + (y - uy)**2)
            if dist < min_dist:
                is_duplicate = True
                break

        if not is_duplicate:
            unique.append([x, y, r])

    return np.array(unique)


# ========================
# 方法F: Otsu + 連通元件分析（b.py方法）
# ========================
def get_otsu_components_params():
    """取得Otsu+連通元件檢測參數"""
    try:
        from config import OTSU_COMPONENTS_PARAMS
        return OTSU_COMPONENTS_PARAMS
    except ImportError:
        return dict(
            min_area=80,
            max_area=600,
            min_circularity=0.65,
            max_aspect_diff=0.4,
            gaussian_ksize=5,
            gaussian_sigma=1.5,
            use_binary_inv=True
        )


def detect_bright_spots(gray: np.ndarray, min_area: int = 5, max_area: int = 3000):
    """
    使用 Otsu 閾值 + 連通元件分析檢測亮點孔洞
    專門適合黑底亮點圖像（如 t_7, t_2）- 參考 run.py

    這個方法的優勢：
    1. Otsu 二值化：自動找到最佳閾值
    2. 開運算去除極小噪點
    3. 使用連通元件找到所有亮點
    4. 適合黑色背景 + 亮色孔洞的情況

    Args:
        gray: 灰階圖像
        min_area: 最小面積閾值（默認5）
        max_area: 最大面積閾值（默認3000）

    Returns:
        list: 圓形列表 [(cx, cy, r), ...]
    """
    # 亮點變成 255 (使用 Otsu 二值化)
    _, bw = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 去掉極小噪點（開運算）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)

    # 連通元件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)

    circles = []
    for i in range(1, num_labels):  # 0 是背景
        area = stats[i, cv2.CC_STAT_AREA]
        if not (min_area <= area <= max_area):
            continue

        cx, cy = centroids[i]
        # 用面積估半徑
        r = int(round((area / np.pi) ** 0.5))
        circles.append((cx, cy, r))

    return circles


def detect_dark_holes(gray: np.ndarray):
    """
    使用 HoughCircles 檢測黑色孔洞
    專門適合灰底黑孔圖像（如 s_1, t_1, t_3）- 參考 run.py

    這個方法的優勢：
    1. HoughCircles 專門找中心黑色凹孔
    2. 對光照不均勻有較好的抵抗力
    3. 參數經過優化，適合標準孔洞檢測

    Args:
        gray: 灰階圖像

    Returns:
        list: 圓形列表 [(x, y, r), ...]
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)

    hc = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=70,      # 保持孔與孔間距，避免重複偵測
        param1=50,       # Canny high threshold
        param2=18,       # Hough 累加器門檻（越大越嚴格）
        minRadius=10,
        maxRadius=15,
    )

    circles = []
    if hc is not None:
        for x, y, r in np.around(hc[0, :]):
            circles.append((float(x), float(y), float(r)))

    return circles


def detect_holes_method_w(gray: np.ndarray):
    """
    Method W: 根據影像平均亮度決定要走哪種流程
    - 黑底亮點 (mean < 80): 使用 detect_bright_spots
    - 灰底黑孔 (mean >= 80): 使用 detect_dark_holes

    參考 run.py 的實現

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (圓形列表, 子方法名稱)
               圓形列表: [(cx, cy, r), ...]
               子方法: "bright_spots" 或 "dark_holes"
    """
    mean_intensity = gray.mean()

    if mean_intensity < 80:
        circles = detect_bright_spots(gray)
        sub_method = "bright_spots"
    else:
        circles = detect_dark_holes(gray)
        sub_method = "dark_holes"

    return circles, sub_method


def detect_bright_spots_with_contours(gray: np.ndarray, min_area: int = 5, max_area: int = 3000):
    """
    detect_bright_spots 的輪廓版本，返回遮罩和輪廓列表（用於兼容性）

    Args:
        gray: 灰階圖像
        min_area: 最小面積閾值
        max_area: 最大面積閾值

    Returns:
        tuple: (遮罩, 輪廓列表, 極性=False)
    """
    # 亮點變成 255 (使用 Otsu 二值化)
    _, bw = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 去掉極小噪點（開運算）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)

    # 連通元件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)

    # 創建遮罩和輪廓列表
    mask = np.zeros_like(gray)
    contours = []

    for i in range(1, num_labels):  # 0 是背景
        area = stats[i, cv2.CC_STAT_AREA]
        if not (min_area <= area <= max_area):
            continue

        # 取出這個label的mask
        mask_i = np.uint8(labels == i)

        # 找輪廓
        cnts, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue

        cnt = cnts[0]
        # 繪製到遮罩
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        contours.append(cnt)

    # 黑底亮點使用正向二值化，極性為False
    polarity = False

    return mask, contours, polarity


def detect_holes_method_b(gray: np.ndarray, min_area: int = 80, max_area: int = 600, min_circ: float = 0.65):
    """
    Method B: 專門處理高噪點圖片（如 t_6, HQ6-*-f-p）
    參考 run.py 的實現

    特點：
    - 灰色背景
    - 中心是黑色圓洞
    - 外圍有亮環
    - 背景充滿噪點

    方法：
    1) 二值化抓黑洞
    2) connectedComponentsWithStats 找連通元件
    3) 用面積 + 圓度過濾出真正的孔洞

    Args:
        gray: 灰階圖像
        min_area: 最小面積閾值（默認80）
        max_area: 最大面積閾值（默認600）
        min_circ: 最小圓度閾值（默認0.65）

    Returns:
        list: 圓形列表 [(cx, cy, r), ...]
    """
    # 1. 降噪
    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)

    # 2. Otsu 反向二值化：黑洞 -> 白，背景 -> 黑
    _, bw = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 3. 連通元件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)

    # 結果存放 (cx, cy, r)
    circles = []

    for i in range(1, num_labels):  # 0 是背景
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue

        x, y, w, h = (
            stats[i, cv2.CC_STAT_LEFT],
            stats[i, cv2.CC_STAT_TOP],
            stats[i, cv2.CC_STAT_WIDTH],
            stats[i, cv2.CC_STAT_HEIGHT],
        )

        # bounding box 要差不多是正方形
        if max(w, h) == 0:
            continue
        if abs(w - h) > 0.4 * max(w, h):
            continue

        # 取出這個 label 的 mask
        mask_i = np.uint8(labels == i)

        # 找轮廓，算圓度 circularity
        contours_i, _ = cv2.findContours(
            mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours_i:
            continue
        cnt = contours_i[0]
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)

        if circularity < min_circ:
            # 太不圓，就當成雜點/污點
            continue

        # 用最小包圓取得更穩定的中心與半徑
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        circles.append((cx, cy, radius))

    return circles


def _circles_to_mask_and_contours(shape, circles, polarity: bool = False):
    """
    將圓列表轉成標準 mask/contours/ polarity 輸出，確保與 auto_polarity 相容。

    Args:
        shape: 原始灰階圖尺寸 (h, w)。
        circles: [(cx, cy, r), ...]。
        polarity: 是否為 inverted 極性。

    Returns:
        tuple: (mask, contours, polarity)
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    contours = []

    for circle in circles:
        if len(circle) < 3:
            continue
        cx, cy, r = circle
        radius = max(int(round(r)), 1)
        center = (int(round(cx)), int(round(cy)))

        # 繪製遮罩
        cv2.circle(mask, center, radius, 255, -1)

        # 以 ellipse2Poly 快速構建對應輪廓點，避免多次 findContours 合併
        contour = cv2.ellipse2Poly(center, (radius, radius), 0, 0, 360, 5)
        if contour.size == 0:
            continue
        contour = contour.reshape((-1, 1, 2))
        contour[:, 0, 0] = np.clip(contour[:, 0, 0], 0, w - 1)
        contour[:, 0, 1] = np.clip(contour[:, 0, 1], 0, h - 1)
        contours.append(contour)

    return mask, contours, polarity


def detect_otsu_components(gray: np.ndarray):
    """
    使用 Otsu二值化 + 連通元件分析檢測孔洞
    專門適合噪點多、有亮環、背景複雜的圖像（如t_6）

    這個方法的優勢：
    1. 使用二值化 + 連通元件，對噪點有較好的抵抗力
    2. 通過面積、圓度、長寬比多重過濾
    3. 適合黑色圓洞 + 外圍亮環的情況
    4. 參數可調，適應不同程度的噪點

    Args:
        gray: 灰階圖像

    Returns:
        tuple: (遮罩, 輪廓列表, 極性=True)
    """
    _OC = get_otsu_components_params()

    # 1. 降噪
    ksize = _OC["gaussian_ksize"]
    if ksize % 2 == 0:
        ksize += 1
    blur = cv2.GaussianBlur(gray, (ksize, ksize), _OC["gaussian_sigma"])

    # 2. Otsu二值化
    if _OC["use_binary_inv"]:
        # 反向二值化：黑洞 -> 白，背景 -> 黑
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. 連通元件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)

    # 創建遮罩和輪廓列表
    mask = np.zeros_like(gray)
    contours = []

    for i in range(1, num_labels):  # 0 是背景
        area = stats[i, cv2.CC_STAT_AREA]

        # 面積過濾
        if area < _OC["min_area"] or area > _OC["max_area"]:
            continue

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        # Bounding box 長寬比檢查（應該接近正方形）
        if max(w, h) == 0:
            continue
        if abs(w - h) > _OC["max_aspect_diff"] * max(w, h):
            continue

        # 取出這個label的mask
        mask_i = np.uint8(labels == i)

        # 找輪廓，計算圓度
        cnts, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue

        cnt = cnts[0]
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = 4.0 * math.pi * area / (perimeter * perimeter)

        # 圓度過濾
        if circularity < _OC["min_circularity"]:
            continue

        # 通過所有過濾條件，添加到結果
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        contours.append(cnt)

    # Otsu+連通元件方法使用反向二值化，極性為True
    polarity = _OC["use_binary_inv"]

    return mask, contours, polarity


# ========================
# 圖片特徵分析模組 - 用於智能分類（參考 run.py）
# ========================
def analyze_image_features(img: np.ndarray):
    """
    分析圖片特徵，用於判斷應該使用哪種檢測方法
    參考 run.py 的實現

    Args:
        img: 灰階圖像

    Returns:
        dict: 特徵字典，包含 edge_density, mean_local_std, mean_intensity
    """
    # 邊緣密度 (Canny)
    edges = cv2.Canny(img, 50, 150)
    edge_density = (edges > 0).sum() / (img.shape[0] * img.shape[1])

    # 局部標準差（噪點指標）
    block_size = 10
    h, w = img.shape
    local_stds = []
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = img[i:i+block_size, j:j+block_size]
            local_stds.append(block.std())
    mean_local_std = np.mean(local_stds)

    # 平均亮度
    mean_intensity = img.mean()

    return {
        'edge_density': edge_density,
        'mean_local_std': mean_local_std,
        'mean_intensity': mean_intensity,
    }


def classify_image_type(img: np.ndarray):
    """
    智能判斷圖片應該用哪種方法處理
    參考 run.py 的實現

    判斷標準：
    - edge_density >= 0.026: 使用 method_b (處理高噪點圖片)
    - 否則: 使用 method_w (標準處理)

    Args:
        img: 灰階圖像

    Returns:
        tuple: (方法名稱, 特徵字典)
               方法名稱: 'method_b' 或 'method_w'
    """
    features = analyze_image_features(img)

    # 主要判斷標準：邊緣密度
    # 高噪點圖片（如 t_6.png, HQ6-*-f-p.png）的邊緣密度明顯高於普通圖片
    if features['edge_density'] >= 0.026:
        return 'method_b', features
    else:
        return 'method_w', features


# ========================
# 智能檢測方法選擇
# ========================
def get_smart_detection_params():
    """取得智能檢測參數"""
    try:
        from config import SMART_DETECTION_PARAMS
        return SMART_DETECTION_PARAMS
    except ImportError:
        return dict(
            noise_threshold=700,
            brightness_variance_threshold=1500,
            brightness_threshold=80,
            edge_density_threshold=0.026,
            default_method="hough_circles",
            enable_auto_select=True,
            use_run_py_classification=True
        )


def analyze_image_characteristics(gray: np.ndarray):
    """
    分析圖像特徵，用於智能選擇檢測方法

    Args:
        gray: 灰階圖像

    Returns:
        dict: 包含圖像特徵的字典
    """
    # 計算噪點強度（使用Laplacian）
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    noise_level = np.var(laplacian)

    # 計算亮度方差
    brightness_variance = np.var(gray)

    # 計算亮度分布
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist.flatten() / hist.sum()

    # 檢測是否有明顯的雙峰（表示有明顯的前景和背景）
    peaks = []
    for i in range(1, 255):
        if hist[i] > hist[i-1] and hist[i] > hist[i+1]:
            if hist[i] > 0.01:  # 峰值必須明顯
                peaks.append((i, hist[i]))

    has_bimodal = len(peaks) >= 2

    return {
        'noise_level': noise_level,
        'brightness_variance': brightness_variance,
        'has_bimodal': has_bimodal,
        'mean_brightness': np.mean(gray),
        'std_brightness': np.std(gray)
    }


def select_detection_method(gray: np.ndarray, force_method: str = None):
    """
    智能選擇最佳檢測方法

    支持兩種分類模式：
    1. run.py 模式：基於 edge_density 判斷使用 method_w 或 method_b
    2. 原始模式：基於多種圖像特徵（Laplacian 方差、亮度等）

    Args:
        gray: 灰階圖像
        force_method: 強制使用特定方法（如果指定）

    Returns:
        str: 選擇的方法名稱
        dict: 圖像特徵分析結果
    """
    _SMART = get_smart_detection_params()

    # 如果指定了強制方法，直接返回
    if force_method:
        return force_method, {}

    # 如果未啟用自動選擇，使用默認方法
    if not _SMART["enable_auto_select"]:
        return _SMART["default_method"], {}

    # 檢查是否使用 run.py 的分類方法
    if _SMART.get("use_run_py_classification", True):
        # 使用 run.py 的分類方法（基於 edge_density）
        method, features = classify_image_type(gray)

        # 將 features 擴展為 characteristics 格式
        characteristics = features.copy()

        if method == 'method_b':
            selected_method = "method_b"
            characteristics['selection_reason'] = f"高噪點圖片 (edge_density={features['edge_density']:.4f})"
        else:  # method_w
            selected_method = "method_w"
            characteristics['selection_reason'] = f"標準圖片 (edge_density={features['edge_density']:.4f})"

        return selected_method, characteristics

    # 原始分類方法（基於 Laplacian 方差等特徵）
    # 分析圖像特徵
    characteristics = analyze_image_characteristics(gray)

    # 額外特徵：平均亮度
    mean_brightness = np.mean(gray)
    characteristics['mean_brightness'] = mean_brightness

    # 決策邏輯（按優先級，參考 t.py 和測試結果優化）
    selected_method = _SMART["default_method"]

    # 取得閾值參數
    noise_thresh = _SMART.get("noise_threshold", 700)
    brightness_thresh = _SMART.get("brightness_threshold", 80)

    # 規則1：極高噪點圖像 → otsu_components
    # 例如 t_6.png (noise=987)
    if characteristics['noise_level'] > 900:
        selected_method = "otsu_components"
        characteristics['selection_reason'] = "極高噪點"

    # 規則2：暗圖（亮色孔洞，暗背景）→ bright_spots
    # 這類圖像通常是黑背景上的黃色孔洞（參考 t.py 的判斷邏輯）
    # 例如 t_7.png, t_2.png (黑底亮點)
    elif mean_brightness < 50:
        selected_method = "bright_spots"
        characteristics['selection_reason'] = "暗圖（黑底亮點）"

    # 規則3：高噪點但不極端 → otsu_components
    # 例如 t_6.png 這種有大量噪點和亮環的圖
    elif characteristics['noise_level'] > noise_thresh:
        selected_method = "otsu_components"
        characteristics['selection_reason'] = "高噪點"

    # 規則4：默認使用 hough_circles（適合大部分乾淨圖像）
    # 例如 s_1.png, t_1.png, t_3.png 等標準灰底黑孔圖
    else:
        selected_method = "hough_circles"
        characteristics['selection_reason'] = "標準圖像"

    return selected_method, characteristics


def detect_smart(gray: np.ndarray, force_method: str = None, verbose: bool = False):
    """
    智能檢測：自動選擇最佳方法或使用指定方法

    Args:
        gray: 灰階圖像
        force_method: 強制使用特定方法（可選）
        verbose: 是否打印選擇信息

    Returns:
        tuple: (遮罩, 輪廓列表, 極性, 方法名稱, 圖像特徵)
    """
    # 選擇方法
    method, characteristics = select_detection_method(gray, force_method)

    if verbose and characteristics:
        print(f"\n智能檢測分析:")
        print(f"  噪點強度: {characteristics.get('noise_level', 0):.2f}")
        print(f"  亮度方差: {characteristics.get('brightness_variance', 0):.2f}")
        print(f"  選擇方法: {method}")
        print(f"  選擇原因: {characteristics.get('selection_reason', 'N/A')}")

    # 執行檢測
    if method == "hough_circles":
        # 使用多參數集檢測以提高檢測率
        mask, contours, polarity = detect_hough_circles_multi_pass(gray)
    elif method == "otsu_components":
        mask, contours, polarity = detect_otsu_components(gray)
    elif method == "bright_spots":
        # Bright-spot specific method (w.py)
        mask, contours, polarity = detect_bright_spots_with_contours(gray)
    elif method == "method_w":
        circles, sub_method = detect_holes_method_w(gray)
        mask, contours, polarity = _circles_to_mask_and_contours(gray.shape, circles, polarity=False)
        if isinstance(characteristics, dict):
            characteristics.setdefault("sub_method", sub_method)
    elif method == "method_b":
        circles = detect_holes_method_b(gray)
        mask, contours, polarity = _circles_to_mask_and_contours(gray.shape, circles, polarity=True)
    else:
        # Fallback to robust multi-pass Hough
        mask, contours, polarity = detect_hough_circles_multi_pass(gray)

    return mask, contours, polarity, method, characteristics


def auto_polarity(gray: np.ndarray, method: str = "otsu_gauss"):
    """
    根據指定方法自動檢測孔洞並判斷極性

    Args:
        gray: 灰階圖像
        method: 檢測方法
                'otsu_gauss' | 'otsu_gauss_enhanced' | 'otsu_gauss_anomaly' |
                'adaptive' | 'anomaly' | 'hough_circles' | 'otsu_components' |
                'method_w' | 'method_b' | 'bright_spots' | 'smart' (smart detection)

    Returns:
        tuple: (遮罩, 輪廓列表, 極性) 或擴展信息
    """
    if method == "otsu_gauss":
        return detect_otsu_gauss(gray)
    elif method == "otsu_gauss_enhanced":
        return detect_otsu_gauss_enhanced(gray)
    elif method == "otsu_gauss_anomaly":
        return detect_otsu_gauss_with_anomaly_detection(gray)
    elif method == "hough_circles":
        return detect_hough_circles(gray)
    elif method == "otsu_components":
        return detect_otsu_components(gray)
    elif method == "method_w":
        circles, _sub_method = detect_holes_method_w(gray)
        return _circles_to_mask_and_contours(gray.shape, circles, polarity=False)
    elif method == "method_b":
        circles = detect_holes_method_b(gray)
        return _circles_to_mask_and_contours(gray.shape, circles, polarity=True)
    elif method == "bright_spots":
        return detect_bright_spots_with_contours(gray)
    elif method == "smart":
        # 智能選擇模式，返回擴展信息
        mask, contours, polarity, selected_method, characteristics = detect_smart(gray, verbose=True)
        return mask, contours, polarity
    elif method == "adaptive":
        return detect_adaptive(gray)
    elif method == "anomaly":
        return detect_anomaly(gray)
    else:
        return detect_otsu_gauss(gray)
