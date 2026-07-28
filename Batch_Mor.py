import os
import numpy as np
import math
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure
from osgeo import gdal

# ===================== [Parameter Configuration] =====================
# FOLDER_PARAMS: Folder path -> Aggregation distance list (meters)
FOLDER_PARAMS = {
    r"E:\30m": [60, 120, 150, 180, 210, 240, 270, 300, 360, 450, 480, 600, 750, 900, 1050, 1200, 1350, 1500, 1650, 1800, 2050, 2100, 2250, 2400, 2550, 2700, 2850, 3000],
    r"E:\100m": [200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1500, 1600, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000, 9500, 10000],
    r"E:\500m": [1000, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000, 7500, 8000, 10000, 12500, 15000, 17500, 20000, 22500, 25000, 27500, 30000, 32500, 35000, 37500, 40000, 42500, 45000, 47500, 50000],
}

INPUT_OUTPUT_PAIRS = [
    (r"E:\30m", r"E:\30m\result_mor30")
    (r"E:\100m", r"E:\100m\result_mor100")
    (r"E:\500m", r"E:\500m\result_mor500")
]

DEFAULT_NODATA = -9999
os.environ['GDAL_CACHEMAX'] = '512'
MAX_PIXELS = 10000000000
# ==========================================================

gdal.PushErrorHandler('CPLQuietErrorHandler')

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

def process_file_morphology(input_path, output_dir, dist):
    try:
        ds = gdal.Open(input_path)
        if ds is None:
            print(f"Cannot open file: {input_path}")
            return
        width = ds.RasterXSize
        height = ds.RasterYSize
        pixel_count = width * height
        if pixel_count > MAX_PIXELS:
            print(f"Skipping oversized image: {input_path}, pixel count: {pixel_count}")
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

        print(f"--- {base_name} (resolution {cell_size}m, aggregation distance {dist}m)")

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

        print(f"  -> Done")

    except Exception as e:
        print(f"  [Error] {input_path}: {e}")

def get_params_by_folder(folder_path):
    for folder, params in FOLDER_PARAMS.items():
        if folder_path.startswith(folder) or folder.startswith(folder_path):
            return params
    print(f"Warning: Folder {folder_path} not found in FOLDER_PARAMS, skipping")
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
                for dist in param_list:
                    print(f"  -> {fname} | aggregation distance={dist}m", end=" ")
                    process_file_morphology(os.path.join(root, fname), output_dir, dist)

    print("\nAll done")
