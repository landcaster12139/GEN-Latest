# -*- coding: UTF-8 -*-

import numpy as np
import cv2
import pywt
import math
import pandas as pd
import os
from osgeo import gdal 
import time
import gc
import sys
from datetime import datetime

# ====================== 全局常量 ======================
# NoData值常量，与readtif函数中保持一致
NODATA_VALUE = -9999
SQRT2 = 1.41421356 # math.sqrt(2)

# ====================== 日志记录设置 ======================
class Logger:
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, "w", encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()

# 设置日志文件
log_file = f"console_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
sys.stdout = Logger(log_file)

# ====================== TIFF预处理：读取TIFF图像并转换为灰度图 ======================
def read_tif(file_path):
    """
    使用 GDAL 读取 TIFF 图像，支持分类栅格数据：
    1. 自动检测 GDAL NoData。
    2. 硬性将 0 值判定为 NoData。
    3. 针对浮点型分类值进行四舍五入，防止精度误差。
    """
    dataset = gdal.Open(file_path)
    if not dataset:
        raise FileNotFoundError(f"Failed to open {file_path}")

    band = dataset.GetRasterBand(1)
    nodata_value_gdal = band.GetNoDataValue()
    
    # 1. 核心修改：先读取为浮点数组进行四舍五入，再转为 int32
    # 这样可以解决 0.9999... 被误判为 0 或 1.000001 无法匹配 1 的问题
    raw_arr = band.ReadAsArray()
    img_arr = np.round(raw_arr).astype(np.int32)
    
    # 2. 构造综合 NoData 掩码（合并 GDAL 定义值与硬性 0 值）
    if nodata_value_gdal is not None:
        # 将 GDAL 的 NoData 值也四舍五入转为整型进行匹配
        gdal_nd_int = int(np.round(nodata_value_gdal))
        nodata_mask = (img_arr == gdal_nd_int) | (img_arr == 0)
    else:
        nodata_mask = (img_arr == 0)
    
    # 3. 统一背景值处理
    # 将所有 NoData 区域（含原来的0）替换为全局常量 NODATA_VALUE (-9999)
    img_arr[nodata_mask] = NODATA_VALUE
    
    # 4. 提取有效数据（后续 SHE、PD 等指标会自动跳过 NoData）
    valid_data = img_arr[~nodata_mask]
    valid_values = np.unique(valid_data)
    valid_pixels = len(valid_data)
    
    print(f"NoData处理: 已识别GDAL值并硬性排除0。总NoData像素: {np.sum(nodata_mask)}")
    print(f"有效数据: 唯一类别数 {len(valid_values)}, 有效像素 {valid_pixels}")

    # 获取元数据
    max_gray_level = np.max(img_arr) if img_arr.size > 0 else 0
    unique_gray_level = len(valid_values)
    geotransform = dataset.GetGeoTransform()
    pixel_width = abs(geotransform[1])
    pixel_height = abs(geotransform[5])
    
    dataset = None
    
    return img_arr, valid_data, nodata_mask, max_gray_level, unique_gray_level, valid_values, valid_pixels, pixel_width, pixel_height

def calculation_gradient_magnitude(img_arr, nodata_mask):
    """
    计算图像的梯度幅值，支持NoData值处理
    :param img_arr: 输入图像数组（NoData值已被readtif替换为NODATA_VALUE）
    :param nodata_mask: NoData掩码（布尔值）
    :return: 梯度幅值矩阵, 梯度方向矩阵
    """
    # 1. 创建 0 值背景图像
    img_for_grad = img_arr.copy().astype(np.float32) # 避免对原始图像数组进行修改
    
    # 2. 仅将 NoData 区域 (-9999) 替换为 0
    img_for_grad[nodata_mask] = 0.0 # 将NoData区域替换为0
    
    # 3. Sobel 滤波计算
    sobel_x = cv2.Sobel(img_for_grad, cv2.CV_32F, 1, 0, ksize=3) # 水平方向梯度
    sobel_y = cv2.Sobel(img_for_grad, cv2.CV_32F, 0, 1, ksize=3) # 垂直方向梯度
    gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2) # 梯度幅值
    
    # 4. 最终结果修正
    gradient_magnitude[nodata_mask] = 0.0 # 将NoData区域替换为0

    return gradient_magnitude # 返回梯度幅值矩阵, 梯度方向矩阵


# def variance_of_gradient_magnitude(gradient_magnitude, img_arr=None):
#     """
#     计算图像的梯度幅值方差GMV，支持NoData值处理
#     :param gradient_magnitude: 梯度幅值矩阵
#     :param img_arr: 原始图像数组
#     :return: 梯度幅值方差
#     """
#     return np.var(gradient_magnitude)
def variance_of_gradient_magnitude(gradient_magnitude, nodata_mask=None, ddof=1):
    if nodata_mask is not None:
        vals = gradient_magnitude[~nodata_mask]
    else:
        vals = gradient_magnitude.ravel()
    if vals.size == 0:
        return 0.0
    return float(np.var(vals, ddof=ddof))


def shannon_entropy(valid_data):
    """
    计算有效像素数据的香农熵SHE。
    :param valid_data: read_tif返回的,已剔除NoData值的一维有效像素数组
    :return: ent_sha:香农熵
    """
    
    if len(valid_data) == 0:
        return 0.0
    
    # hist, _ = np.histogram(valid_data.ravel(), bins=num_gray_level, density=False) #使用原始值计算直方图，使用值映射方式，确保相同空间分布产生相同结果
    # 使用实际的数据范围，不进行值映射
    #hist, _ = np.histogram(valid_data, bins='auto', density=False)
    """
    基于类别频率计算香农熵，避免 histogram 自动分箱导致熵为 0 的问题
    """
    values, counts = np.unique(valid_data, return_counts=True)
    # 只有一个类别时，熵应为 0
    if counts.size <= 1:
        return 0.0
    # total = hist.sum()
    # if total == 0:
    #     return 0.0   
    # prob = hist / total
    # prob = prob[prob > 0]

    total = counts.sum()
    prob = counts.astype(np.float64) / total
    prob = prob[prob > 0]
    ent_sha = -np.sum(prob * np.log2(prob))
    return ent_sha


def getGlcm(img_arr, d_x, d_y, num_gray_level):
    """
    获取灰度共生矩阵(GLCM)，保持像素值的物理意义，支持NoData值处理
    :param img_arr: 输入图像数组（NoData值已被readtif替换为NODATA_VALUE）
    :param d_x: x方向偏移量
    :param d_y: y方向偏移量
    :param num_gray_level: 灰度级数（此参数保留以保持接口兼容性，但不再使用）
    :return: ret: 归一化的灰度共生矩阵
    """
    # 添加调试信息
    unique_values = np.unique(img_arr)
    print(f"GLCM调试 - 图像唯一值: {unique_values}")
    # print(f"GLCM调试 - 使用全局NODATA_VALUE: {NODATA_VALUE}")
    
    if len(unique_values) < 1:
        print("Skipping GLCM calculation: not enough unique pixel values.")
        return np.zeros((1, 1))  # 如果图像灰度级太少，返回一个零矩阵

    srcdata = img_arr.copy()
    (height, width) = img_arr.shape

    # 改进的灰度级处理：基于实际数据范围，保持像素值的物理意义
    # 与readtif处理方式一致：NoData值已被替换为NODATA_VALUE
    # 直接使用read_tif已经处理过的有效数据，避免重复处理
    valid_mask = (srcdata != NODATA_VALUE)
    valid_data = srcdata[valid_mask]
    print(f"GLCM调试 - NoData值: {NODATA_VALUE}, 掩码有效像素: {np.sum(valid_mask)}/{srcdata.size}")
    
    # 计算实际的数据范围
    if len(valid_data) > 0:
        actual_min = np.min(valid_data)
        actual_max = np.max(valid_data)
        actual_range = actual_max - actual_min + 1
        
        print(f"GLCM调试 - 实际数据范围: {actual_min} 到 {actual_max}, 级数: {actual_range}")
        # print(f"GLCM调试 - 保持像素值物理意义，不进行值映射")
        
        # 确保数据类型一致，避免精度问题
        if srcdata.dtype != np.int32:
            srcdata = srcdata.astype(np.int32)
        
        # 创建GLCM矩阵，使用实际值域
        ret = np.zeros((actual_range, actual_range))
        
        print(f"GLCM调试 - GLCM矩阵大小: {actual_range}x{actual_range}")
        
    else:
        # 没有有效数据
        print("GLCM调试 - 没有有效像素数据")
        return np.zeros((1, 1)) # 如果没有有效像素数据，返回零矩阵

    # 计算有效像素对数量（排除NoData值）
    valid_pairs = 0
    total_pairs = 0
    skipped_nodata_pairs = 0
    
    for j in range(height - d_y):
        for i in range(width - d_x):
            total_pairs += 1
            val1 = srcdata[j][i]
            val2 = srcdata[j + d_y][i + d_x]
            
            # 跳过包含NoData值的像素对
            if val1 == NODATA_VALUE or val2 == NODATA_VALUE:
                skipped_nodata_pairs += 1
                continue
            
            # 使用原始值作为索引，保持物理意义
            idx1 = val1 - actual_min
            idx2 = val2 - actual_min
            ret[idx1][idx2] += 1.0
            valid_pairs += 1
    
    print(f"GLCM调试 - 总像素对数: {total_pairs}, 有效像素对数: {valid_pairs}, 跳过nodata像素对数: {skipped_nodata_pairs}")

    # 使用有效像素对数量进行归一化
    if valid_pairs > 0:
        ret = ret / float(valid_pairs)
        print(f"GLCM调试 - GLCM矩阵非零元素数: {np.sum(ret > 0)}")
    else:
        # 如果没有有效像素对，返回零矩阵
        print("GLCM调试 - 警告：没有有效像素对！")
        ret = np.zeros_like(ret)
    
    print(f"GLCM调试 - 灰度共生矩阵形状: {ret.shape}")
    return ret # 返回归一化的灰度共生矩阵


def Glcm_feature_calculate(Glcm):
    """
    从灰度共生矩阵计算纹理特征（仅保留对比度 Con 的计算，其他特征返回 0，以保持与现有调用处的返回值兼容）
    :param Glcm: 灰度共生矩阵（numpy数组）
    :return: 五个纹理特征值(熵(Ent)，对比度(Con)，角二阶矩(Asm)，逆差矩(Idm)，相关性(Cor))
    """
    Ent = 0.0  # 熵
    Con = 0.0  # 对比度
    Asm = 0.0  # 角二阶矩/能量
    Idm = 0.0  # 逆差矩
    Cor = 0.0  # 相关性

    # 获取GLCM矩阵的实际大小
    num_gray_level = Glcm.shape[0]

    # 计算矩阵总和，必要时避免除以0
    total = np.sum(Glcm)
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # 使用原本的逐元素遍历方式计算对比度（保持原实现），不计算其他特征
    for i in range(num_gray_level):
        for j in range(num_gray_level):
            Con += (i - j) * (i - j) * Glcm[i][j] * Glcm[i][j]

    return Ent, Con, Asm, Idm, Cor

def calculate_common_metrics(img, unique_values, valid_pixels=None):
    """
    计算所有景观生态学指标的公共部分
    只计算真正需要的部分，避免不必要的计算
    :param img: 输入图像（NoData值已被readtif替换为NODATA_VALUE）
    :param unique_values: 唯一类别值
    :param valid_pixels: 有效像素数（可选，避免重复计算）
    :return: 公共计算结果字典
    """
    num_classes = len(unique_values)
    
    # 保持原始数据类型，避免精度损失
    # 确保数据类型一致，但不要强制转换为int
    if img.dtype != np.int32:
        img_quantized = img.astype(np.int32)
    else:
        img_quantized = img.copy()
    
    height, width = img_quantized.shape
    total_pixels = height * width
    
    # 计算有效像素数量（排除NoData值）
    if valid_pixels is not None:
        # 使用传入的 valid_pixels，避免重复计算
        pass
    else:
        # 与readtif处理方式一致：NoData值已被替换为NODATA_VALUE
        valid_pixels = np.sum(img_quantized != NODATA_VALUE)
    
    # 计算各类别的面积比例 P_i（CONTAG, AI, SHEI需要）
    P_i = {}
    for class_value in unique_values:
        pixel_count = np.sum(img_quantized == class_value)
        P_i[class_value] = pixel_count / valid_pixels
    
    return {
        'unique_values': unique_values, # 唯一类别值
        'num_classes': num_classes, # 类别数量
        'img_quantized': img_quantized, # 量化后的图像
        'height': height, # 图像高度
        'width': width, # 图像宽度
        'total_pixels': total_pixels, # 总像素数
        'valid_pixels': valid_pixels, # 有效像素数
        'nodata_value': NODATA_VALUE, # NoData值（使用全局常量）
        'P_i': P_i # 各类别面积比例
    }



def patch_density(img, num_classes=None, valid_pixels=None, pixel_width=None, pixel_height=None):
    """
    计算斑块密度PD (Patch Density)并返回斑块密度和斑块数量（PN）
    说明：PD 以 patches/km² 为单位返回（默认实现）
    公式: PD = total_patches / (A_km2) 其中 A_km2 为景观面积 km²
    :param img: 输入图像（NoData值已被readtif替换为NODATA_VALUE）
    :param num_classes: 类别数量（可选）
    :param valid_pixels: 有效像素数（可选，避免重复计算）
    :param pixel_width: 像元宽度（米），用于将像元数转换为面积
    :param pixel_height: 像元高度（米），用于将像元数转换为面积
    :return: pd: 斑块密度（patches/km²）, pn: 斑块总数
    """
    # 与readtif处理方式一致：NoData值已被替换为NODATA_VALUE
    unique_values = np.unique(img[img != NODATA_VALUE])
    
    # 计算公共指标
    common_metrics = calculate_common_metrics(img, unique_values, valid_pixels)
    
    unique_values = common_metrics['unique_values']
    img_quantized = common_metrics['img_quantized']
    height = common_metrics['height']
    width = common_metrics['width']
    valid_pixels = common_metrics['valid_pixels']
    
    # 计算各类别的斑块数量
    patch_counts = {}
    area_counts = {}
    pixel_counts = {}  # 斑块密度需要统计像素数量
    
    for class_value in unique_values:
        # 创建二值图像
        binary_img = (img_quantized == class_value).astype(np.uint8)
        
        # 统计该类别的像素数量
        pixel_count = np.sum(binary_img)
        pixel_counts[class_value] = pixel_count
        
        # 使用connectedComponentsWithStats计算连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_img, connectivity=8)
        patch_counts[class_value] = max(0, num_labels - 1)  # 减去OpenCV内部背景标签，并确保非负
        
        # 统计各连通区域的面积
        if num_labels > 1:  # 有前景区域
            areas = stats[1:, cv2.CC_STAT_AREA]  # 跳过背景（索引0）
            area_counts[class_value] = areas.tolist()
        else:
            area_counts[class_value] = []
    
    # 计算斑块密度与斑块总数
    total_patches = int(sum(patch_counts.values()))
    pn = total_patches

    # 如果没有提供像元尺寸，返回 pn 并保持向后兼容：pd 以 patches/pixel 表示
    if pixel_width is None or pixel_height is None:
        pd = total_patches / valid_pixels if valid_pixels > 0 else 0
        return pd, pn

    # 使用像元尺寸计算总面积并返回标准单位 patches/km²
    pixel_area_m2 = float(pixel_width) * float(pixel_height) 
    total_area_m2 = valid_pixels * pixel_area_m2
    if total_area_m2 <= 0:
        pd = 0.0
    else:
        total_area_km2 = total_area_m2 / 1e6
        pd = total_patches / total_area_km2  # patches per km²
    
    return pd, pn


def total_edge_density(img, valid_pixels, pixel_width, pixel_height):
    """
    计算总边缘密度 (TED)，使用矢量化操作并遵循8连通规则。
    TED = E / A (米/平方米)
    边缘 E 严格只计算两个不同【非NODATA类别】之间的边界，并包含有效数据的外部边界。

    :param img: 输入图像数组
    :param valid_pixels: 有效像素数量 (非NODATA)
    :param pixel_width: 像素宽度 (米)
    :param pixel_height: 像素高度 (米)
    :return: ted: 总边缘密度 (米/平方米)
    """
    rows, cols = img.shape

    # 1. 计算总有效面积 (A)
    pixel_area = pixel_width * pixel_height
    total_area = valid_pixels * pixel_area
    
    if total_area == 0:
        return 0.0

    # 掩膜：有效数据为 True (1)，NODATA 为 False (0)
    valid_mask = img != NODATA_VALUE 

    # 2. 内部边缘长度计算 (E_internal) - 只计算两个有效类别之间的边界
    
    # 初始化内部边缘计数数组
    h_count = np.zeros((rows, cols - 1), dtype=bool)
    v_count = np.zeros((rows - 1, cols), dtype=bool)
    d1_count = np.zeros((rows - 1, cols - 1), dtype=bool)
    d2_count = np.zeros((rows - 1, cols - 1), dtype=bool)
    
    # --- 轴向 (水平/垂直) 边缘 ---
    
    # 水平边缘: (左 != 右) AND (左是有效数据) AND (右是有效数据)
    h_count = (img[:, :-1] != img[:, 1:]) & valid_mask[:, :-1] & valid_mask[:, 1:]
    
    # 垂直边缘: (上 != 下) AND (上是有效数据) AND (下是有效数据)
    v_count = (img[:-1, :] != img[1:, :]) & valid_mask[:-1, :] & valid_mask[1:, :]

    # --- 对角线边缘 ---

    # 对角线1 (左上 vs 右下): (左上 != 右下) AND (两者都是有效数据)
    d1_count = (img[:-1, :-1] != img[1:, 1:]) & valid_mask[:-1, :-1] & valid_mask[1:, 1:]
    
    # 对角线2 (右上 vs 左下): (右上 != 左下) AND (两者都是有效数据)
    d2_count = (img[:-1, 1:] != img[1:, :-1]) & valid_mask[:-1, 1:] & valid_mask[1:, :-1]
    
    # 累加内部边缘长度 E_internal
    horizontal_edges = np.sum(h_count)
    vertical_edges = np.sum(v_count)
    diag1_edges = np.sum(d1_count)
    diag2_edges = np.sum(d2_count)

    E_internal = (horizontal_edges * pixel_height) + \
                 (vertical_edges * pixel_width) + \
                 ((diag1_edges + diag2_edges) * SQRT2 * pixel_width) # 假设 pixel_width ≈ pixel_height

    # 3. 外部边缘长度计算 (E_external) - 仅计算有效数据的外部边界
    E_external = 0.0

    # 顶部和底部边缘 (水平边长)
    E_external += np.sum(valid_mask[0, :]) * pixel_height  # 顶部有效像元数 * 边长
    E_external += np.sum(valid_mask[rows - 1, :]) * pixel_height # 底部有效像元数 * 边长

    # 左侧和右侧边缘 (垂直边长)
    E_external += np.sum(valid_mask[:, 0]) * pixel_width  # 左侧有效像元数 * 边长
    E_external += np.sum(valid_mask[:, cols - 1]) * pixel_width # 右侧有效像元数 * 边长
            
    # 找到四个角点中的有效像元数
    valid_corners = 0
    if valid_mask[0, 0]: valid_corners += 1
    if valid_mask[0, cols - 1]: valid_corners += 1
    if valid_mask[rows - 1, 0]: valid_corners += 1
    if valid_mask[rows - 1, cols - 1]: valid_corners += 1

    if pixel_width == pixel_height:
        E_external -= valid_corners * pixel_width

    # 4. 总边缘 E
    E = E_internal + E_external
    
    # 5. 计算 TED
    ted = E / total_area
    
    return ted

# ====================== 结果输出 ======================
def calculate_all_complexity(img_path, progress_info=None):
    """
    计算所有图像复杂度指标（不再计算时间，仅返回结果）
    :param img_path: TIFF图像路径
    :param progress_info: 进度信息（可选）
    :return: 特征值列表 或 None（出错时）
    """
    try:
        # 读取TIFF图像
        img_arr, valid_data, nodata_mask, max_gray_level, unique_gray_level, valid_values, valid_pixels, pixel_width, pixel_height = read_tif(img_path)
        print(f"✅ 图像读取完成 - 尺寸: {img_arr.shape}, 类别数: {unique_gray_level}")

        print(f"【调试信息】图像数据类型: {img_arr.dtype}")
        print(f"【调试信息】图像唯一值数量: {len(np.unique(img_arr))}")

        # ================== 仅计算 PD：原 6 指标相关计算已注释 ==================
        gradient_mag = calculation_gradient_magnitude(img_arr, nodata_mask)  # 计算梯度幅值矩阵
        # vgm = variance_of_gradient_magnitude(gradient_mag, img_arr)         # 梯度幅值方差（旧调用）
        vgm = variance_of_gradient_magnitude(gradient_mag, nodata_mask)      # 梯度幅值方差 GMV

        ent_sha = shannon_entropy(valid_data)                                # 香农熵 SHE

        # 4. GLCM纹理特征（对比度 CON）
        print("开始计算GLCM纹理特征...")
        glcm_0 = getGlcm(img_arr, 1, 0, unique_gray_level)
        print("灰度共生矩阵生成完成")
        # ent_glcm, con, asm, idm, cor = Glcm_feature_calculate(glcm_0)
        _, con, _, _, _ = Glcm_feature_calculate(glcm_0)
        print("✅ GLCM纹理特征计算完成")


        # 6. 景观生态学指标
        pd, pn = patch_density(img_arr, unique_gray_level, valid_pixels=valid_pixels, pixel_width=pixel_width, pixel_height=pixel_height)
        ted = total_edge_density(img_arr, valid_pixels, pixel_width, pixel_height)

        # height, width = img_arr.shape
        # total_area_km2 = (width * height * abs(pixel_width * pixel_height)) / 1_000_000
        #print("-" * 30)
        #print(f"【调试信息】 行列数: {width} x {height}")
        #print(f"【调试信息】 像元尺寸: {pixel_width} x {pixel_height}")
        #print(f"【调试信息】 计算的总面积 (km2): {total_area_km2}")
        print(f"【调试信息】 斑块数量 (PN): {pn}")
        print(f"【调试信息】 最终 PD 值: {pd}")
        print("-" * 30)

        # 清理内存
        del img_arr
        gc.collect()

        # 组装结果（只返回指标，不返回时间）
        # 原返回顺序: SHE, GMV, CON, PD, PN, TED（已停用）
        complexity_features = [ent_sha, vgm, con, pd, pn, ted]
        #complexity_features = [con, pn]

        # 仅返回：PD
        #complexity_features = [pd]

        return complexity_features

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None


# ====================== 开始批量计算TIFF数据，并输出结果 ========================
def process_dir(intput_path, output_path, complexity_file):
    """
    处理指定目录中的所有 TIFF 文件，计算所有特征，并将结果直接导出到 Excel（不再写入中间 txt 文件）
    :param intput_path: 输入数据文件夹路径
    :param output_path: 输出结果文件夹路径
    :param complexity_file: 仍保留该参数以保持兼容性，但不再作为 txt 输出使用
    """
    print(f"检查目录路径: {intput_path}")  # 打印路径确认

    # 检查输入目录是否存在
    if not os.path.exists(intput_path):
        print(f"输入目录不存在: {intput_path}")
        return

    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)

    # 遍历指定目录下的所有 tif 文件
    tif_files = [f for f in os.listdir(intput_path) if f.endswith('.tif')]

    if not tif_files:
        print("未找到TIF文件")
        return

    print(f"找到 {len(tif_files)} 个TIF文件")

    # 在内存中收集结果，最后写入 Excel
    results = []

    # 处理每个文件
    for i, filename in enumerate(tif_files, 1):
        file_path = os.path.join(intput_path, filename)
        print(f"\n{'='*50}")
        print(f"正在处理第 {i}/{len(tif_files)} 个文件: {filename}")
        print(f"{'='*50}")

        try:
            progress_info = f"{i}/{len(tif_files)}"
            complexity_features = calculate_all_complexity(file_path, progress_info)

            if complexity_features:
                # complexity_features: [SHE, GMV, CON, PD, PN, TED]
                row = [filename] + complexity_features
                results.append(row)
                print(f"✅ {filename} 处理完成")
            else:
                print(f"❌ {filename} 处理失败：未返回结果")
                #results.append([filename, np.nan,np.nan,np.nan,np.nan,np.nan,np.nan])
                results.append([filename, np.nan])

        except Exception as e:
            print(f"❌ 处理 {filename} 时出错: {e}")
            #results.append([filename, np.nan,np.nan,np.nan,np.nan,np.nan,np.nan])
            results.append([filename, np.nan])
            continue

        # 每处理完一个文件后清理内存
        gc.collect()
        print(f"✅ {filename} 内存已处理")

    # 将结果写入 Excel
    print("\n正在生成Excel文件...")
    columns_complexity = ['File Name', 'SHE', 'GMV', 'CON', 'PD', 'PN', 'TED']
    #columns_complexity = ['File Name', 'PD']

    try:
        if len(results) == 0:
            print("没有可写入的结果，跳过生成 Excel")
        else:
            df = pd.DataFrame(results, columns=columns_complexity)
            # 使用传入的 complexity_file 名称生成 Excel 名称（若可用），否则使用默认名
            try:
                base_name = os.path.basename(complexity_file).split('.')[0]
                excel_name = base_name + '.xlsx' if base_name else 'result.xlsx'
            except Exception:
                excel_name = 'result.xlsx'
            excel_path = os.path.join(output_path, excel_name)
            df.to_excel(excel_path, index=False)
            print(f"✅ 结果已保存到: {excel_path}")
    except Exception as e:
        print(f"❌ 生成Excel文件时出错: {e}")

    # 关闭日志文件并恢复标准输出
    if hasattr(sys.stdout, 'close'):
        sys.stdout.close()
        sys.stdout = sys.__stdout__
        print(f"✅ 控制台输出已保存到: {log_file}")


if __name__ == '__main__':
    # 输入tif数据路径
    # tif_dir_path = r"D:\0-NNU_USE\桌面工作\2-图像概化\caiyang_newdata"
    tif_dir_path = r"E:\result0617\SNIC2"

    # 输出excel结果路径
    # output_excel_path = r"D:\0-NNU_USE\桌面工作\2-图像概化\caiyang_newdata"
    output_excel_path = r"E:\result0617\SNIC2"
    # 处理目录并导出结果（直接指定最终 Excel 名称，无中间 txt 文件）
    process_dir(tif_dir_path, output_excel_path, os.path.join(output_excel_path, 'SNIC_results-0617.xlsx'))
