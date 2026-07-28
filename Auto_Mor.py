import os
import time
import numpy as np
import math
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure
from osgeo import gdal
import pandas as pd
import psutil
import threading
from datetime import datetime

# ===================== 【参数配置区】 =====================
INPUT_OUTPUT_PAIRS = [
    (r"E:\gen_dataset_resolution-0513", r"E:\result_lateset\Mor"),
    #(r"E:\result_lateset\Res", r"E:\result_lateset\Res+Mor")
]

DEFAULT_NODATA = -9999
os.environ['GDAL_CACHEMAX'] = '512'
MAX_PIXELS = 10000000000
# ==========================================================

gdal.PushErrorHandler('CPLQuietErrorHandler')

class MemoryMonitor:
    def __init__(self):
        self.keep_running = True
        self.peak_memory = 0
        self.process = psutil.Process(os.getpid())

    def monitor(self):
        while self.keep_running:
            try:
                curr_mem = self.process.memory_info().rss / (1024 * 1024)
                if curr_mem > self.peak_memory:
                    self.peak_memory = curr_mem
            except: pass
            time.sleep(0.001)

    def stop(self):
        self.keep_running = False

    def reset_peak(self):
        self.peak_memory = 0

def get_safe_nodata(data_type, original_nodata=None):
    if np.issubdtype(data_type, np.integer):
        info = np.iinfo(data_type)
        recommended = {
            np.int8: -128,
            np.int16: -32768,
            np.int32: -9999,
            np.int64: -9999,
            np.uint8: 255,
            np.uint16: 65535,
            np.uint32: 4294967295,
            np.uint64: 18446744073709551615,
        }
        rec_val = recommended.get(data_type, DEFAULT_NODATA)
        if rec_val < info.min or rec_val > info.max:
            rec_val = info.min
    else:
        info = None
        rec_val = -9999.0 if data_type in (np.float32, np.float64) else DEFAULT_NODATA

    if original_nodata is not None:
        try:
            if info:
                if info.min <= original_nodata <= info.max:
                    return original_nodata
            else:
                return original_nodata
        except:
            pass
    return rec_val

def morphological_operation(img, cell_size, nodata_value, min_patch_distance, operation='closing'):
    iterations = max(1, math.ceil(min_patch_distance / (2 * cell_size)))
    ideal_pad = iterations
    h, w = img.shape
    max_pad = max(1, min(h, w) // 2)
    pad_width = min(ideal_pad, max_pad)
    
    img_padded = np.pad(img, pad_width, mode='constant', constant_values=nodata_value)
    
    result_padded = np.full_like(img_padded, nodata_value)
    structure = generate_binary_structure(2, 1)
    unique_values = np.unique(img_padded)
    
    for value in unique_values:
        if value == nodata_value or value == 0:
            continue
        mask = (img_padded == value)
        if not np.any(mask):
            continue
        if operation == 'closing':
            temp = binary_dilation(mask, structure=structure, iterations=iterations)
            temp = binary_erosion(temp, structure=structure, iterations=iterations)
        else:
            temp = mask.copy()
        result_padded[temp] = value
    
    result = result_padded[pad_width:-pad_width, pad_width:-pad_width]
    return result

def process_file_morphology(input_path, output_dir, stats_list):
    monitor = MemoryMonitor()
    monitor_thread = threading.Thread(target=monitor.monitor)
    monitor_thread.daemon = True
    monitor_thread.start()

    try:
        ds = gdal.Open(input_path)
        if ds is None:
            print(f"无法打开文件: {input_path}")
            return
        width = ds.RasterXSize
        height = ds.RasterYSize
        pixel_count = width * height
        if pixel_count > MAX_PIXELS:
            print(f"跳过超大影像: {input_path}，像元数: {pixel_count}")
            return

        geotrans = ds.GetGeoTransform()
        proj = ds.GetProjection()
        band = ds.GetRasterBand(1)
        data = band.ReadAsArray()
        cell_size = abs(geotrans[1])
        base_name = os.path.basename(input_path)

        raw_dtype = data.dtype
        original_nodata = band.GetNoDataValue()
        nodata_val = get_safe_nodata(raw_dtype, original_nodata)

        if original_nodata is not None and original_nodata != nodata_val:
            try:
                np.array([original_nodata], dtype=raw_dtype)
                data[data == original_nodata] = nodata_val
            except:
                pass

        # 动态计算聚合间距（对数二次拟合）
        # C = 188.2141 - 31.6770*ln(B) + 1.3960*ln(B)^2
        # B=原始像素数量, C=聚合像素数量
        original_pixels = width * height
        ln_x = np.log(original_pixels)
        target_pixels = 188.2141 - 31.6770 * ln_x + 1.3960 * ln_x**2
        target_param = max(cell_size, target_pixels * cell_size)
        multiplier = max(1, round(target_param / cell_size))
        dist = multiplier * cell_size

        print(f"\n--- 正在处理: {base_name} (分辨率 {cell_size}m, dtype={raw_dtype}) ---")
        print(f"    原始像素数: {original_pixels}, 聚合像素数: {target_pixels:.2f}")
        print(f"    公式目标参数: {target_param:.2f} m")
        print(f"    聚合间距: {dist:.2f} m (分辨率 x {multiplier})")
        print(f"    NoData: {nodata_val} (原始: {original_nodata})")

        res_start_time = time.time()
        monitor.reset_peak()

        processed_data = morphological_operation(data, cell_size, nodata_val, dist, 'closing')

        nodata_mask = (data == nodata_val)
        processed_data[nodata_mask] = nodata_val

        filename = f"{os.path.splitext(base_name)[0]}_morph_{int(dist)}m.tif"
        out_path = os.path.join(output_dir, filename)

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(out_path, width, height, 1,
                               band.DataType, options=['COMPRESS=LZW'])
        out_ds.SetGeoTransform(geotrans)
        out_ds.SetProjection(proj)
        out_band = out_ds.GetRasterBand(1)
        out_band.SetNoDataValue(float(nodata_val))
        out_band.WriteArray(processed_data)
        out_ds = None

        duration = time.time() - res_start_time
        peak_mb = monitor.peak_memory

        stats_list.append({
            "源文件夹": os.path.basename(os.path.dirname(input_path)),
            "文件名": base_name,
            "数据类型": str(raw_dtype),
            "实际分辨率(m)": round(cell_size, 2),
            "原始像素数": original_pixels,
            "聚合像素数": round(target_pixels, 2),
            "目标参数(米)": round(target_param, 2),
            "聚合间距(米)": round(dist, 2),
            "NoData值": nodata_val,
            "图像尺寸": f"{width}x{height}",
            "峰值内存(MB)": round(peak_mb, 3),
            "耗时(s)": round(duration, 3)
        })
        print(f"  -> 完成 | 内存: {peak_mb:.3f} MB | 耗时: {duration:.3f}s")

    except Exception as e:
        print(f"  [Error] {input_path}: {e}")
    finally:
        monitor.stop()
        monitor_thread.join()

if __name__ == "__main__":
    global_start = time.time()
    output_groups = {}

    for input_dir, output_dir in INPUT_OUTPUT_PAIRS:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        if output_dir not in output_groups:
            output_groups[output_dir] = []
        print(f"\n开始形态学处理任务: {input_dir} -> {output_dir}")
        # 递归遍历所有子目录
        for root, dirs, files in os.walk(input_dir):
            tif_files = [f for f in files if f.lower().endswith(".tif")]
            for fname in tif_files:
                input_path = os.path.join(root, fname)
                process_file_morphology(input_path, output_dir, output_groups[output_dir])

    for out_path, stats in output_groups.items():
        if stats:
            df = pd.DataFrame(stats)
            report_name = f"形态学统计报告_{datetime.now().strftime('%m%d_%H%M')}.xlsx"
            df.to_excel(os.path.join(out_path, report_name), index=False)
            print(f"\n[报告已保存] {os.path.join(out_path, report_name)}")

    print(f"\n全部完成，总计耗时: {(time.time()-global_start)/60:.2f} 分钟")
