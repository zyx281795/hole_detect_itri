import cv2
import numpy as np
import os
import glob
from datetime import datetime
import sys

# Windows 编码设置
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())


# ============================================================================
# 图片特征分析模块 - 用于智能分类
# ============================================================================
def analyze_image_features(img):
    """
    分析图片特征，用于判断应该使用哪种检测方法
    返回特征字典
    """
    # 边缘密度 (Canny)
    edges = cv2.Canny(img, 50, 150)
    edge_density = (edges > 0).sum() / (img.shape[0] * img.shape[1])

    # 局部标准差（噪点指标）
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


def classify_image_type(img):
    """
    智能判断图片应该用哪种方法处理

    判断标准：
    - edge_density >= 0.026: 使用 method_b (处理高噪点图片)
    - 否则: 使用 method_w (标准处理)

    返回: 'method_b' 或 'method_w'
    """
    features = analyze_image_features(img)

    # 主要判断标准：边缘密度
    # 高噪点图片（如 t_6.png, HQ6-*-f-p.png）的边缘密度明显高于普通图片
    if features['edge_density'] >= 0.026:
        return 'method_b', features
    else:
        return 'method_w', features


# ============================================================================
# Method W: 标准检测方法（来自 w.py）
# ============================================================================
def detect_bright_spots(img, min_area=5, max_area=3000):
    """
    黑底 + 亮点 (t_7, t_2 这种)：
    Otsu 二值化 + 开运算 + connectedComponents，
    用质心当中心、面积推半径。
    """
    # 亮点变成 255
    _, bw = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 去掉极小噪点
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)

    circles = []
    for i in range(1, num_labels):  # 0 是背景
        area = stats[i, cv2.CC_STAT_AREA]
        if not (min_area <= area <= max_area):
            continue

        cx, cy = centroids[i]
        # 用面积估半径
        r = int(round((area / np.pi) ** 0.5))
        circles.append((cx, cy, r))

    return circles


def detect_dark_holes(img):
    """
    灰底 + 黑孔 (s_1, t_1, t_3 这种)：
    用 HoughCircles 专门找中心黑色凹孔。
    """
    blur = cv2.GaussianBlur(img, (5, 5), 1.5)

    hc = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=70,      # 保持孔与孔间距，避免重复侦测
        param1=50,       # Canny high threshold
        param2=18,       # Hough 累加器门槛（越大越严格）
        minRadius=10,
        maxRadius=15,
    )

    circles = []
    if hc is not None:
        for x, y, r in np.around(hc[0, :]):
            circles.append((float(x), float(y), float(r)))

    return circles


def detect_holes_method_w(img):
    """
    Method W: 根据影像平均亮度决定要走哪种流程
    - 黑底亮点 (mean < 80)
    - 灰底黑孔 (mean >= 80)
    """
    mean_intensity = img.mean()

    if mean_intensity < 80:
        circles = detect_bright_spots(img)
        sub_method = "bright_spots"
    else:
        circles = detect_dark_holes(img)
        sub_method = "dark_holes"

    return circles, sub_method


# ============================================================================
# Method B: 高噪点图片检测方法（来自 b.py）
# ============================================================================
def detect_holes_method_b(img, min_area=80, max_area=600, min_circ=0.65):
    """
    Method B: 专门处理高噪点图片 (如 t_6, HQ6-*-f-p)

    特点：
    - 灰色背景
    - 中心是黑色圆洞
    - 外围有亮环
    - 背景充满噪点

    方法：
    1) 二值化抓黑洞
    2) connectedComponentsWithStats 找连通元件
    3) 用面积 + 圆度过滤出真正的孔洞
    """
    # 1. 降噪
    blur = cv2.GaussianBlur(img, (5, 5), 1.5)

    # 2. Otsu 反向二值化：黑洞 -> 白，背景 -> 黑
    _, bw = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 3. 连通元件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)

    # 结果存放 (cx, cy, r)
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

        # 取出这个 label 的 mask
        mask_i = np.uint8(labels == i)

        # 找轮廓，算圆度 circularity
        contours, _ = cv2.findContours(
            mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            continue
        cnt = contours[0]
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)

        if circularity < min_circ:
            # 太不圆，就当成杂点/污点
            continue

        # 用最小包圆取得更稳定的中心与半径
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        circles.append((cx, cy, radius))

    return circles


# ============================================================================
# 绘图模块
# ============================================================================
def draw_circles(img, circles, text=None,
                 color_circle=(0, 255, 0),
                 color_center=(0, 0, 255)):
    """绘制检测结果"""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for cx, cy, r in circles:
        cx_i, cy_i, r_i = int(cx), int(cy), int(r)
        cv2.circle(out, (cx_i, cy_i), r_i, color_circle, 2)
        cv2.circle(out, (cx_i, cy_i), 2, color_center, 3)

    if text is not None:
        # 多行文字显示
        y_offset = 25
        for line in text.split('\n'):
            cv2.putText(
                out,
                line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            y_offset += 25

    return out


# ============================================================================
# 主处理函数
# ============================================================================
def process_image(img_path, output_dir="./results"):
    """
    智能处理单张图片

    流程：
    1. 读取图片
    2. 分析特征，自动判断使用哪种方法
    3. 应用对应的检测方法
    4. 绘制并保存结果
    5. 返回检测信息
    """
    # 读取图片
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    filename = os.path.basename(img_path)

    # 智能分类
    method, features = classify_image_type(img)

    # 应用对应的检测方法
    if method == 'method_b':
        circles = detect_holes_method_b(img)
        sub_method = "noisy_image"
    else:  # method_w
        circles, sub_method = detect_holes_method_w(img)

    # 准备显示文字
    text = f"Method: {method} ({sub_method})\n"
    text += f"Holes: {len(circles)}\n"
    text += f"Edge density: {features['edge_density']:.4f}"

    # 绘制结果
    out = draw_circles(img, circles, text=text)

    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"detected_{filename}")
    cv2.imwrite(output_path, out)

    # 返回处理信息
    return {
        'filename': filename,
        'method': method,
        'sub_method': sub_method,
        'holes_count': len(circles),
        'edge_density': features['edge_density'],
        'mean_local_std': features['mean_local_std'],
        'mean_intensity': features['mean_intensity'],
        'output_path': output_path,
    }


def process_all_images(output_dir="./results"):
    """
    批量处理当前目录下的所有 PNG 图片
    """
    # 获取所有 PNG 图片
    image_files = glob.glob("*.png")

    if not image_files:
        print("未找到任何 PNG 图片文件")
        return

    print("=" * 80)
    print(f"智能图片检测系统")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"找到 {len(image_files)} 张图片")
    print("=" * 80)

    # 处理每张图片
    results = []
    method_b_count = 0
    method_w_count = 0

    for img_path in sorted(image_files):
        print(f"\n处理中: {img_path}")
        result = process_image(img_path, output_dir)

        if result:
            results.append(result)

            # 统计
            if result['method'] == 'method_b':
                method_b_count += 1
            else:
                method_w_count += 1

            # 打印结果
            print(f"  方法: {result['method']} ({result['sub_method']})")
            print(f"  检测到孔洞数: {result['holes_count']}")
            print(f"  边缘密度: {result['edge_density']:.4f}")
            print(f"  已保存至: {result['output_path']}")

    # 生成总结报告
    print("\n" + "=" * 80)
    print("处理完成！")
    print("=" * 80)
    print(f"\n总图片数: {len(results)}")
    print(f"  - Method B (高噪点): {method_b_count} 张")
    print(f"  - Method W (标准): {method_w_count} 张")

    # 按方法分类显示
    print("\n使用 Method B (高噪点处理) 的图片:")
    for r in results:
        if r['method'] == 'method_b':
            print(f"  - {r['filename']}: {r['holes_count']} 孔洞")

    print("\n使用 Method W (标准处理) 的图片:")
    for r in results:
        if r['method'] == 'method_w':
            print(f"  - {r['filename']}: {r['holes_count']} 孔洞 ({r['sub_method']})")

    print(f"\n所有结果已保存至: {os.path.abspath(output_dir)}")
    print("=" * 80)

    return results


# ============================================================================
# 主程序入口
# ============================================================================
if __name__ == "__main__":
    # 设置输出目录
    output_directory = "./results"

    print("\n智能图片孔洞检测系统")
    print("自动分类并处理不同类型的图片\n")

    # 处理所有图片
    results = process_all_images(output_directory)

    print("\n按任意键退出...")
    # input()  # 取消注释以等待用户按键
