#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import sys
import os
from pathlib import Path

# 设置Windows控制台编码
if sys.platform == 'win32':
    os.system('chcp 65001 > nul')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='ignore')

# 导入检测模块
from image_io import read_gray
from detection_methods import detect_otsu_gauss_with_anomaly_detection


def detect_holes_with_anomaly(image_path, output_path=None):
    """
    检测孔洞并分类异常孔洞

    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径（可选）

    Returns:
        tuple: (正常孔洞数, 异常孔洞数, 异常详情)
    """
    print(f"\n处理图像: {image_path}")

    # 1. 读取图像
    gray = read_gray(str(image_path))
    print(f"图像大小: {gray.shape}")

    # 2. 使用新的检测方法（包含异常检测）
    mask, contours, polarity, anomaly_info = detect_otsu_gauss_with_anomaly_detection(gray)

    # 3. 获取结果
    normal_count = len(anomaly_info['normal_indices'])
    anomaly_count = len(anomaly_info['anomaly_indices'])

    print(f"\n检测结果:")
    print(f"  总孔洞数: {len(contours)}")
    print(f"  正常孔洞: {normal_count}")
    print(f"  异常孔洞: {anomaly_count}")

    # 4. 显示异常孔洞详情
    if anomaly_count > 0:
        print(f"\n异常孔洞详情:")
        for detail in anomaly_info['anomaly_details']:
            reasons = '; '.join(detail['reasons'])
            print(f"  孔洞#{detail['index']}: "
                  f"面积={detail['area']:.1f}px², "
                  f"圆度={detail['circularity']:.4f}, "
                  f"原因: {reasons}")

    # 5. 创建可视化（如果指定了输出路径）
    if output_path:
        base_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # 绘制正常孔洞（绿色）
        for idx in anomaly_info['normal_indices']:
            cv2.drawContours(base_bgr, [contours[idx]], -1, (0, 255, 0), 2)

        # 绘制异常孔洞（红色，更粗）
        for idx in anomaly_info['anomaly_indices']:
            cv2.drawContours(base_bgr, [contours[idx]], -1, (0, 0, 255), 3)

        # 添加图例
        cv2.putText(base_bgr, f"Normal: {normal_count} (Green)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(base_bgr, f"Anomaly: {anomaly_count} (Red)", (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 保存结果
        cv2.imwrite(str(output_path), base_bgr)
        print(f"\n可视化结果已保存: {output_path}")

    return normal_count, anomaly_count, anomaly_info['anomaly_details']


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("使用方法: python example_anomaly_detection.py <图像路径> [输出路径]")
        print("\n示例:")
        print("  python example_anomaly_detection.py test/s_1.png")
        print("  python example_anomaly_detection.py test/s_1.png output.png")
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        print(f"错误: 文件不存在 - {image_path}")
        sys.exit(1)

    # 确定输出路径
    if len(sys.argv) >= 3:
        output_path = Path(sys.argv[2])
    else:
        output_path = image_path.parent / f"{image_path.stem}_anomaly_result.png"

    # 执行检测
    detect_holes_with_anomaly(image_path, output_path)


if __name__ == "__main__":
    main()
