import os
import math
from osgeo import gdal
import numpy as np
from scipy.ndimage import zoom

NODATA_VALUE = -9999

os.environ['GDAL_CACHEMAX'] = '512'

# ===================== [Parameter Configuration] =====================
# FOLDER_PARAMS: Folder Path -> Target Resolution List (meters)
FOLDER_PARAMS = {
    r"E:\30m": [60, 90, 120, 150, 180, 210, 240, 270, 300, 450, 600, 750, 900, 1050, 1200, 1350, 1500],
    r"E:\100m": [200, 300, 400, 500, 600, 700, 800, 900, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000],
    r"E:\500m": [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 7500, 10000, 12500, 15000, 15000, 17500, 20000, 22500, 25000],
}

INPUT_OUTPUT_PAIRS = [
    (r"E:\30m", r"E:\30m\result_res30")
    (r"E:\100m", r"E:\100m\result_res100")
    (r"E:\500m", r"E:\500m\result_res500")
]
# ==========================================================

gdal.PushErrorHandler('CPLQuietErrorHandler')

def process_file(input_path, output_dir, target_res):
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

        if is_degree:
            scale = (original_res * 111000) / target_res
        else:
            scale = original_res / target_res

        out_w = max(1, int(width * scale))
        out_h = max(1, int(height * scale))

        unique_values = np.unique(data)
        unique_values = unique_values[(unique_values > 0) & (unique_values <= 20)]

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

        print(f"  -> {base_name}: {original_res}m -> {target_res}m | {width}x{height} -> {out_w}x{out_h}")

        ds = None
    except Exception as e:
        print(f"  [Error] {base_name}: {e}")

def get_params_by_folder(folder_path):
    for folder, params in FOLDER_PARAMS.items():
        if folder_path.startswith(folder) or folder.startswith(folder_path):
            return params
    print(f"Warning: Folder {folder_path} is not in FOLDER_PARAMS, skipping processing")
    return None

if __name__ == "__main__":
    for input_dir, output_dir in INPUT_OUTPUT_PAIRS:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"\n{input_dir} -> {output_dir}")

        param_list = get_params_by_folder(input_dir)
        if param_list is None:
            continue

        for root, dirs, files in os.walk(input_dir):
            tif_files = [f for f in files if f.lower().endswith(".tif")]
            for fname in tif_files:
                for target_res in param_list:
                    print(f"  -> {fname} | Target Resolution={target_res}m", end=" ")
                    process_file(os.path.join(root, fname), output_dir, target_res)

    print("\nAll done")
