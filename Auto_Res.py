import os
import math
from osgeo import gdal
import numpy as np
import time
from scipy.ndimage import zoom
import pandas as pd
from datetime import datetime
import psutil
import threading

NODATA_VALUE = -9999
A = 18.78
B = 0.6702

os.environ['GDAL_CACHEMAX'] = '512'

INPUT_OUTPUT_PAIRS = [
    (r"E:\gen_dataset_resolution-0706", r"E:\result_lateset\Res0706"),

    #(r"E:\gen_resolution\100m", r"D:\Test_Data\ceshi1\caiyang0605"),
    #(r"E:\gen_resolution\500m", r"D:\Test_Data\ceshi1\caiyang0605"),
]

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
            except:
                pass
            time.sleep(0.1)

    def stop(self):
        self.keep_running = False

    def reset_peak(self):
        self.peak_memory = 0

def calc_target_res(original_res, width, height):
    original_pixels = width * height
    target_pixels = A * (original_pixels ** B)
    target_res = (original_pixels * original_res) / target_pixels
    multiplier = max(1, math.ceil(target_res / original_res))
    return multiplier * original_res

def process_file(input_path, output_dir, stats_list):
    monitor = MemoryMonitor()
    monitor_thread = threading.Thread(target=monitor.monitor)
    monitor_thread.daemon = True
    monitor_thread.start()

    try:
        ds = gdal.Open(input_path)
        if ds is None:
            return

        width = ds.RasterXSize
        height = ds.RasterYSize
        geotrans = ds.GetGeoTransform()
        proj = ds.GetProjection()
        band = ds.GetRasterBand(1)
        data = band.ReadAsArray()
        nodata_val = band.GetNoDataValue() if band.GetNoDataValue() is not None else NODATA_VALUE
        base_name = os.path.basename(input_path)

        original_res = abs(geotrans[1])
        is_degree = original_res < 0.1

        target_res = calc_target_res(original_res, width, height)
        if is_degree:
            scale = (original_res * 111000) / target_res
        else:
            scale = original_res / target_res

        out_w = max(1, int(width * scale))
        out_h = max(1, int(height * scale))

        unique_values = np.unique(data)
        unique_values = unique_values[(unique_values > 0) & (unique_values <= 20)]

        res_start_time = time.time()
        monitor.reset_peak()

        final_resampled = np.zeros((out_h, out_w), dtype=data.dtype)
        zoom_y, zoom_x = out_h / height, out_w / width

        for val in unique_values:
            mask = (data == val).astype(np.uint8)
            resampled_mask = zoom(mask, (zoom_y, zoom_x), order=0)
            final_resampled[resampled_mask > 0] = val
            del mask, resampled_mask

        filename = f"{os.path.splitext(base_name)[0]}_{int(target_res)}m.tif"
        out_path = os.path.join(output_dir, filename)

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(out_path, out_w, out_h, 1, band.DataType, options=['COMPRESS=LZW'])
        new_res_unit = geotrans[1] / scale
        out_ds.SetGeoTransform((geotrans[0], new_res_unit, 0, geotrans[3], 0, geotrans[5] / scale))
        if proj:
            out_ds.SetProjection(proj)
        out_band = out_ds.GetRasterBand(1)
        out_band.SetNoDataValue(float(nodata_val))
        out_band.WriteArray(final_resampled)
        out_ds = None

        duration = time.time() - res_start_time
        stats_list.append({
            "源目录": os.path.basename(os.path.dirname(input_path)),
            "文件名": base_name,
            "原始像素数": width * height,
            "目标像素数": int(A * ((width * height) ** B)),
            "原始分辨率(m)": original_res,
            "目标分辨率(m)": target_res,
            "图像尺寸": f"{out_w}x{out_h}",
            "峰值内存(MB)": round(monitor.peak_memory, 2),
            "耗时(s)": round(duration, 2)
        })
        print(f"  -> {base_name}: {original_res}m -> {target_res}m | {width}x{height} -> {out_w}x{out_h} | {duration:.1f}s")

        ds = None
    except Exception as e:
        print(f"  [Error] {base_name}: {e}")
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

        print(f"\n{input_dir} -> {output_dir}")

        for root, dirs, files in os.walk(input_dir):
            tif_files = [f for f in files if f.lower().endswith(".tif")]
            for fname in tif_files:
                process_file(os.path.join(root, fname), output_dir, output_groups[output_dir])

    for out_path, stats in output_groups.items():
        if stats:
            df = pd.DataFrame(stats)
            report_name = f"重采样统计_{datetime.now().strftime('%m%d_%H%M')}.xlsx"
            final_report_path = os.path.join(out_path, report_name)
            df.to_excel(final_report_path, index=False)
            print(f"\n[报告已保存] {final_report_path}")

    print(f"\n全部完成，总耗时: {(time.time()-global_start)/60:.2f} 分钟")
