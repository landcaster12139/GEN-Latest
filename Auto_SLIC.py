import os
import numpy as np
import rasterio
import glob
import time
import psutil
import threading
import pandas as pd
import gc
from datetime import datetime
import tempfile
import shutil

# 检查并导入 scikit-image
try:
    from skimage.segmentation import slic
except ImportError:
    print("error")
    exit(1)

# ===================== 【参数配置区】 =====================
SPATIAL_RANGE_THRESHOLDS = [
    (0,          10**12,     400),   # 空间范围 < 10^12 → n_segments = 400
    (10**12,     float('inf'), 1000), # 空间范围 >= 10^12 → n_segments = 1000
]

INPUT_OUTPUT_PAIRS = [
    (r"E:\result_lateset\Res", r"E:\result_lateset\Res+SLIC")
]

REPORT_SAVE_DIR = r"D:\Test_Data"

COMPACTNESS = 5
MAX_GRAY_LEVELS = 99
MAX_PIXELS = 1000000000
NODATA_VALUE = -9999

os.environ['GDAL_CACHEMAX'] = '512'
# ==========================================================

class MemoryMonitor:
    def __init__(self):
        self.peak_memory = 0
        self.monitoring = False
        self.process = psutil.Process(os.getpid())

    def start_monitoring(self):
        self.monitoring = True
        self.peak_memory = self.get_current_memory()
        def monitor():
            while self.monitoring:
                try:
                    current_memory = self.get_current_memory()
                    if current_memory > self.peak_memory:
                        self.peak_memory = current_memory
                except:
                    pass
                time.sleep(0.1)
        self.thread = threading.Thread(target=monitor)
        self.thread.daemon = True
        self.thread.start()

    def stop_monitoring(self):
        self.monitoring = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=1)
        return self.peak_memory

    def get_current_memory(self):
        return self.process.memory_info().rss / 1024 / 1024

def get_params_by_spatial_range(total_pixels, cell_size):
    spatial_range = total_pixels * (cell_size ** 2)
    for min_range, max_range, n_segments in SPATIAL_RANGE_THRESHOLDS:
        if min_range <= spatial_range < max_range:
            return n_segments, spatial_range
    print(f"警告：空间范围 {spatial_range} 不在任何定义的区间内，跳过处理")
    return None, None

class SNICProcessor:
    def __init__(self, n_segments, compactness, max_gray_levels, nodata_value, max_pixels):
        self.n_segments = n_segments
        self.compactness = compactness
        self.max_gray_levels = max_gray_levels
        self.nodata_value = nodata_value
        self.max_pixels = max_pixels

    def check_image_size(self, image_shape):
        total_pixels = image_shape[0] * image_shape[1]
        return total_pixels <= self.max_pixels, total_pixels

    def snic_segmentation(self, image):
        """使用 scikit-image 的 SLIC 算法"""
        height, width = image.shape

        # 创建有效像素掩码（排除 nodata 和 nan）
        valid_mask = (image != self.nodata_value) & (~np.isnan(image))

        # 构造用于 SLIC 的临时图像：无效区域填 0
        image_for_slic = image.copy()
        image_for_slic[~valid_mask] = 0.0

        # 将单波段扩展为 3 通道
        image_3ch = np.stack([image_for_slic, image_for_slic, image_for_slic], axis=-1)

        # 调用 SLIC
        labels_full = slic(
            image_3ch,
            n_segments=self.n_segments,
            compactness=self.compactness,
            sigma=0,
            start_label=0,
            enforce_connectivity=True,
            channel_axis=-1
        )

        # 将无效像素的标签强制设为 -1
        labels = np.full_like(image, -1, dtype=np.int32)
        labels[valid_mask] = labels_full[valid_mask]

        return labels

    def denoise(self, image, labels):
        denoised = np.full_like(image, self.nodata_value)
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels != -1]
        for lab in unique_labels:
            mask = (labels == lab)
            if not np.any(mask):
                continue
            vals = image[mask]
            u_vals, counts = np.unique(vals, return_counts=True)
            dom_val = u_vals[np.argmax(counts)]
            denoised[mask] = dom_val
        return denoised

def process_single_file(input_path, output_path, n_segments, memory_monitor):
    start_time = time.time()
    image = None
    labels = None
    output_array = None

    try:
        memory_monitor.start_monitoring()

        # 使用临时文件来避免TIFF写入问题
        with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp_file:
            tmp_path = tmp_file.name

        try:
            with rasterio.open(input_path) as src:
                processor = SNICProcessor(n_segments, COMPACTNESS, MAX_GRAY_LEVELS, NODATA_VALUE, MAX_PIXELS)
                is_ok, _ = processor.check_image_size(src.shape)
                if not is_ok:
                    memory_monitor.stop_monitoring()
                    return False, time.time()-start_time, 0, "跳过-尺寸过大"

                image = src.read(1).astype(np.float32)
                if src.nodata is not None:
                    image[image == src.nodata] = NODATA_VALUE

                valid_mask = (image != NODATA_VALUE) & (~np.isnan(image))
                valid_vals = np.unique(image[valid_mask])

                if len(valid_vals) > MAX_GRAY_LEVELS:
                    output_array = np.full_like(image, NODATA_VALUE)
                else:
                    labels = processor.snic_segmentation(image)
                    output_array = processor.denoise(image, labels)

                # 创建最简单的profile
                profile = {
                    'driver': 'GTiff',
                    'dtype': 'float32',
                    'nodata': NODATA_VALUE,
                    'width': src.width,
                    'height': src.height,
                    'count': 1,
                    'crs': src.crs,
                    'transform': src.transform
                }

                # 先写入临时文件
                with rasterio.open(tmp_path, 'w', **profile) as dst:
                    dst.write(output_array.astype(np.float32), 1)

            # 从临时文件复制到目标文件
            if os.path.exists(output_path):
                os.remove(output_path)
            shutil.copy2(tmp_path, output_path)

        finally:
            # 清理临时文件
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        peak = memory_monitor.stop_monitoring()
        del image, labels, output_array
        gc.collect()
        return True, time.time()-start_time, peak, "成功"
    except Exception as e:
        print(f"处理文件 {input_path} 时出错: {str(e)}")
        if 'image' in locals():
            del image
        if 'labels' in locals():
            del labels
        gc.collect()
        return False, time.time()-start_time, memory_monitor.stop_monitoring(), f"错误: {str(e)}"

def save_excel_report(data_list, save_path, sheet_prefix=""):
    if not data_list:
        return
    df = pd.DataFrame(data_list)
    try:
        with pd.ExcelWriter(save_path, engine='xlsxwriter') as writer:
            df.to_excel(writer, sheet_name=f'{sheet_prefix}详细记录', index=False)
            summary = df.groupby('n_segments').agg({'耗时(秒)': 'mean', '内存峰值(MB)': 'mean', '状态': 'count'})
            summary.columns = ['平均耗时', '平均内存', '任务数']
            summary.to_excel(writer, sheet_name='参数统计')
    except Exception as e:
        print(f"写入报表失败: {e}")

def main():
    os.makedirs(REPORT_SAVE_DIR, exist_ok=True)
    all_global_results = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for input_path, output_base in INPUT_OUTPUT_PAIRS:
        if not os.path.exists(input_path):
            print(f"路径不存在，跳过: {input_path}")
            continue

        os.makedirs(output_base, exist_ok=True)
        files = glob.glob(os.path.join(input_path, "**", "*.tif"), recursive=True)

        print(f"\n正在处理文件夹: {input_path} ({len(files)}个文件)")
        folder_results = []

        for f_path in files:
            fname = os.path.basename(f_path)
            try:
                with rasterio.open(f_path) as src:
                    height, width = src.shape
                    total_pixels = height * width
                    cell_size = abs(src.transform[0])
            except Exception as e:
                print(f"  无法打开文件 {fname}: {e}")
                continue

            n_segments, spatial_range = get_params_by_spatial_range(total_pixels, cell_size)
            if n_segments is None:
                print(f"  [Skip] {fname}: 像素数量 {total_pixels} 无法匹配参数")
                continue

            name_part, ext_part = os.path.splitext(fname)

            print(f"  -> {fname} (空间范围 {spatial_range:.2e}) | n_segments={n_segments}", end=" ", flush=True)
            out_file_path = os.path.join(output_base, f"{name_part}_snic{n_segments}{ext_part}")

            mon = MemoryMonitor()
            success, duration, peak_mem, status = process_single_file(f_path, out_file_path, n_segments, mon)

            print(f"| {status} | {duration:.3f}s | {peak_mem:.3f}MB")

            res_item = {
                '时间戳': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                '源文件夹': input_path,
                '原文件名': fname,
                '像素数量': total_pixels,
                '分辨率(m)': round(cell_size, 2),
                '空间范围': round(spatial_range, 2),
                'n_segments': n_segments,
                '耗时(秒)': round(duration, 3),
                '内存峰值(MB)': round(peak_mem, 3),
                '状态': status
            }
            folder_results.append(res_item)
            all_global_results.append(res_item)
            gc.collect()

            current_rss = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
            print(f"  [内存监控] 完成当前文件后驻留物理内存: {current_rss:.2f} MB")
            gc.collect()

        if folder_results:
            rep_path = os.path.join(output_base, f"Report_{os.path.basename(output_base)}_{ts}.xlsx")
            save_excel_report(folder_results, rep_path)

    if all_global_results:
        final_path = os.path.join(REPORT_SAVE_DIR, f"SNIC_Summary_Final_{ts}.xlsx")
        save_excel_report(all_global_results, final_path, "汇总_")
        print(f"\n全部任务结束，汇总报表已生成: {final_path}")

if __name__ == "__main__":
    main()
