import os
import time
import gc
import math
import tempfile
import numpy as np
import pandas as pd
import psutil
import threading
from datetime import datetime

from osgeo import gdal, ogr, osr
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure, zoom
from shapely.geometry import shape
from shapely import wkt as shapely_wkt
from shapely.ops import unary_union
from PIL import Image

try:
    from skimage.segmentation import slic
except ImportError:
    print("Error: scikit-image library is not installed. Please run 'pip install scikit-image' to install.")
    exit(1)

# ===================== [Parameter Configuration] =====================
INPUT_DIR = r"E:\3-全流程测试灾害数据集\progressive_data"
OUTPUT_DIR = r"E:\Progressive"

DEFAULT_NODATA = -9999
MAX_PIXELS = 10_000_000_000

RES_A = 18.78
RES_B = 0.6702

SLIC_COMPACTNESS = 5
SLIC_MAX_GRAY_LEVELS = 99
SLIC_MAX_PIXELS = 1_000_000_000
SLIC_SPATIAL_THRESHOLDS = [
    (0, 10**12, 400),
    (10**12, float('inf'), 1000),
]

os.environ['GDAL_CACHEMAX'] = '512'
gdal.PushErrorHandler('CPLQuietErrorHandler')

# PNG color mapping: keys are grade values, values are RGBA tuples
PNG_COLOR_MAP = {
    1: (0, 0, 255, 255),
    2: (173, 216, 230, 255),
    3: (255, 255, 0, 255),
    4: (255, 182, 193, 255),
    5: (255, 165, 0, 255),
    6: (139, 0, 0, 255),
}

PNG_NODATA_COLOR = (0, 0, 0, 0)
# ==========================================================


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
            time.sleep(0.001)

    def stop(self):
        self.keep_running = False

    def reset_peak(self):
        self.peak_memory = 0


def get_safe_nodata(data_type, original_nodata=None):
    if np.issubdtype(data_type, np.integer):
        info = np.iinfo(data_type)
        recommended = {
            np.int8: -128, np.int16: -32768, np.int32: -9999, np.int64: -9999,
            np.uint8: 255, np.uint16: 65535, np.uint32: 4294967295,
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


# ===================== [Morphological Processing] =====================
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


def calc_morph_dist(original_pixels, cell_size):
    ln_x = np.log(original_pixels)
    target_pixels = 188.2141 - 31.6770 * ln_x + 1.3960 * ln_x**2
    target_param = max(cell_size, target_pixels * cell_size)
    multiplier = max(1, round(target_param / cell_size))
    dist = multiplier * cell_size
    return dist, target_pixels, target_param


# ===================== [Resampling Processing] =====================
def calc_target_res(original_res, width, height):
    original_pixels = width * height
    target_pixels = RES_A * (original_pixels ** RES_B)
    target_res = (original_pixels * original_res) / target_pixels
    multiplier = max(1, math.ceil(target_res / original_res))
    return multiplier * original_res


def resample_by_class(data, original_res, width, height, nodata_val):
    target_res = calc_target_res(original_res, width, height)
    scale = original_res / target_res
    out_w = max(1, int(width * scale))
    out_h = max(1, int(height * scale))

    unique_values = np.unique(data)
    unique_values = unique_values[(unique_values > 0) & (unique_values != nodata_val)]

    final_resampled = np.zeros((out_h, out_w), dtype=data.dtype)
    zoom_y, zoom_x = out_h / height, out_w / width

    for val in unique_values:
        mask = (data == val).astype(np.uint8)
        resampled_mask = zoom(mask, (zoom_y, zoom_x), order=0)
        final_resampled[resampled_mask > 0] = val
        del mask, resampled_mask

    new_res = original_res / scale
    return final_resampled, target_res, new_res


# ===================== [SLIC Superpixel Segmentation] =====================
def get_slic_n_segments(total_pixels, cell_size):
    spatial_range = total_pixels * (cell_size ** 2)
    for min_range, max_range, n_seg in SLIC_SPATIAL_THRESHOLDS:
        if min_range <= spatial_range < max_range:
            return n_seg, spatial_range
    return None, spatial_range


def slic_segmentation(image, n_segments, nodata_value, compactness=SLIC_COMPACTNESS):
    image_for_slic = image.copy().astype(np.float32)
    valid_mask = (image_for_slic != nodata_value) & (~np.isnan(image_for_slic))
    image_for_slic[~valid_mask] = 0.0

    image_3ch = np.stack([image_for_slic, image_for_slic, image_for_slic], axis=-1)

    labels_full = slic(
        image_3ch,
        n_segments=n_segments,
        compactness=compactness,
        sigma=0,
        start_label=0,
        enforce_connectivity=True,
        channel_axis=-1
    )

    labels = np.full_like(image, -1, dtype=np.int32)
    labels[valid_mask] = labels_full[valid_mask]
    return labels


def slic_denoise(image, labels, nodata_value):
    denoised = np.full_like(image, nodata_value)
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


# ===================== [TIF Read/Write] =====================
def read_tif(file_path):
    ds = gdal.Open(file_path)
    if ds is None:
        return None
    band = ds.GetRasterBand(1)
    data = band.ReadAsArray()
    geotrans = ds.GetGeoTransform()
    proj = ds.GetProjection()
    nodata_raw = band.GetNoDataValue()
    dtype = band.DataType
    width = ds.RasterXSize
    height = ds.RasterYSize
    ds = None
    return {
        'data': data,
        'geotrans': geotrans,
        'proj': proj,
        'nodata_raw': nodata_raw,
        'dtype': dtype,
        'width': width,
        'height': height,
    }


def write_tif(data, geotrans, proj, dtype, nodata_val, out_path):
    h, w = data.shape
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(out_path, w, h, 1, dtype, options=['COMPRESS=LZW'])
    out_ds.SetGeoTransform(geotrans)
    if proj:
        out_ds.SetProjection(proj)
    out_band = out_ds.GetRasterBand(1)
    out_band.SetNoDataValue(float(nodata_val))
    out_band.WriteArray(data)
    out_ds = None


# ===================== [PNG Output] =====================
def tif_to_png(data, nodata_val, out_path):
    if data is None or data.size == 0:
        return

    h, w = data.shape
    colored = np.zeros((h, w, 4), dtype=np.uint8)

    valid_mask = (data != nodata_val) & (~np.isnan(data)) if np.issubdtype(data.dtype, np.floating) \
        else (data != nodata_val)

    data_int = np.round(data).astype(np.int32)
    nodata_int = int(round(nodata_val)) if isinstance(nodata_val, float) else int(nodata_val)

    bg = (data_int == 0) | (data_int == nodata_int) | (~valid_mask)
    colored[bg] = PNG_NODATA_COLOR

    for v_int, color in PNG_COLOR_MAP.items():
        if v_int == 0:
            continue
        mask = (data_int == v_int)
        colored[mask] = color

    pil_img = Image.fromarray(colored, 'RGBA')
    pil_img.save(out_path, 'PNG', dpi=(300, 300))


# ===================== [Vectorization] =====================
def raster_to_shapes(data, geotrans, proj, nodata_val):
    import tempfile

    valid_mask = (data != nodata_val) & (~np.isnan(data)) if np.issubdtype(data.dtype, np.floating) \
        else (data != nodata_val)

    int_data = np.zeros_like(data, dtype=np.int32)
    int_data[valid_mask] = np.round(data[valid_mask]).astype(np.int32)
    int_nodata = -9999
    int_data[~valid_mask] = int_nodata

    mask_band_arr = valid_mask.astype(np.uint8)

    temp_tif = tempfile.mktemp(suffix='_polygonize.tif')
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(temp_tif, data.shape[1], data.shape[0], 2, gdal.GDT_Int32, options=['COMPRESS=LZW'])
    out_ds.SetGeoTransform(geotrans)
    if proj:
        out_ds.SetProjection(proj)

    b1 = out_ds.GetRasterBand(1)
    b1.SetNoDataValue(int_nodata)
    b1.WriteArray(int_data)

    b2 = out_ds.GetRasterBand(2)
    b2.SetNoDataValue(0)
    b2.WriteArray(mask_band_arr)
    out_ds = None

    driver = ogr.GetDriverByName('Memory')
    ds = driver.CreateDataSource('')
    srs = osr.SpatialReference()
    if proj:
        srs.ImportFromWkt(proj)
    else:
        srs.ImportFromEPSG(4326)
    layer = ds.CreateLayer('polygons', srs, ogr.wkbPolygon)

    layer.CreateField(ogr.FieldDefn('grade', ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn('area', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('center_x', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('center_y', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('tl_x', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('tl_y', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('br_x', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('br_y', ogr.OFTReal))

    src_ds = gdal.Open(temp_tif)
    src_band = src_ds.GetRasterBand(1)
    mask_band = src_ds.GetRasterBand(2)

    gdal.Polygonize(src_band, mask_band, layer, 0, [], callback=None)
    src_ds = None

    need_transform = False
    transform = None
    if proj:
        src_srs = osr.SpatialReference()
        src_srs.ImportFromWkt(proj)
        dst_srs = osr.SpatialReference()
        dst_srs.ImportFromEPSG(4326)
        if not src_srs.IsSame(dst_srs):
            need_transform = True
            transform = osr.CoordinateTransformation(src_srs, dst_srs)

    result_features = []
    for feat in layer:
        geom = feat.GetGeometryRef()
        if geom is None:
            continue
        grade = feat.GetField('grade')
        if grade == 0 or grade == int_nodata:
            continue
        wkt = geom.ExportToWkt()
        shp_geom = shapely_wkt.loads(wkt)

        bounds = shp_geom.bounds
        center = shp_geom.centroid
        pixel_area = shp_geom.area

        if need_transform:
            c_x, c_y, _ = transform.TransformPoint(center.x, center.y)
            tl_x, tl_y, _ = transform.TransformPoint(bounds[0], bounds[3])
            br_x, br_y, _ = transform.TransformPoint(bounds[2], bounds[1])
        else:
            c_x, c_y = center.x, center.y
            tl_x, tl_y = bounds[0], bounds[3]
            br_x, br_y = bounds[2], bounds[1]

        feature = {
            'geometry': shp_geom,
            'grade': int(grade),
            'area': round(pixel_area, 4),
            'center_x': round(c_x, 6),
            'center_y': round(c_y, 6),
            'tl_x': round(tl_x, 6),
            'tl_y': round(tl_y, 6),
            'br_x': round(br_x, 6),
            'br_y': round(br_y, 6),
        }
        result_features.append(feature)

    ds = None
    if os.path.exists(temp_tif):
        os.remove(temp_tif)

    return result_features


def vectorize_to_shp(features, geotrans, proj, out_path):
    driver = ogr.GetDriverByName('ESRI Shapefile')
    if os.path.exists(out_path):
        os.remove(out_path)
    ds = driver.CreateDataSource(out_path)

    srs = osr.SpatialReference()
    if proj:
        srs.ImportFromWkt(proj)
    else:
        srs.ImportFromEPSG(4326)

    layer = ds.CreateLayer('polygons', srs, ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('grade', ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn('area', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('center_x', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('center_y', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('tl_x', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('tl_y', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('br_x', ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn('br_y', ogr.OFTReal))

    for feat in features:
        ogr_feat = ogr.Feature(layer.GetLayerDefn())
        ogr_geom = ogr.CreateGeometryFromWkt(feat['geometry'].wkt)
        ogr_feat.SetGeometry(ogr_geom)
        ogr_feat.SetField('grade', feat['grade'])
        ogr_feat.SetField('area', feat['area'])
        ogr_feat.SetField('center_x', feat['center_x'])
        ogr_feat.SetField('center_y', feat['center_y'])
        ogr_feat.SetField('tl_x', feat['tl_x'])
        ogr_feat.SetField('tl_y', feat['tl_y'])
        ogr_feat.SetField('br_x', feat['br_x'])
        ogr_feat.SetField('br_y', feat['br_y'])
        layer.CreateFeature(ogr_feat)
        ogr_feat = None

    ds = None
    return out_path


# ===================== [Convex Hull Merge] =====================
def convex_hull_merge(features, geotrans, proj, out_path):
    if not features:
        return None

    all_geoms = [f['geometry'] for f in features]
    union_geom = unary_union(all_geoms)
    hull_geom = union_geom.convex_hull

    total_area = hull_geom.area

    driver = ogr.GetDriverByName('ESRI Shapefile')
    if os.path.exists(out_path):
        os.remove(out_path)
    ds = driver.CreateDataSource(out_path)

    srs = osr.SpatialReference()
    if proj:
        srs.ImportFromWkt(proj)
    else:
        srs.ImportFromEPSG(4326)

    layer = ds.CreateLayer('hull', srs, ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('area', ogr.OFTReal))

    ogr_feat = ogr.Feature(layer.GetLayerDefn())
    ogr_geom = ogr.CreateGeometryFromWkt(hull_geom.wkt)
    ogr_feat.SetGeometry(ogr_geom)
    ogr_feat.SetField('area', round(total_area, 4))
    layer.CreateFeature(ogr_feat)
    ogr_feat = None

    ds = None
    return out_path


# ===================== [Main Processing Pipeline] =====================
def process_single_tif(input_path, tif_dir, shp_dir, hull_dir, png_dir, stats_list):
    monitor = MemoryMonitor()
    monitor_thread = threading.Thread(target=monitor.monitor)
    monitor_thread.daemon = True
    monitor_thread.start()

    start_time = time.time()
    base_name = os.path.basename(input_path)
    name_part = os.path.splitext(base_name)[0]

    try:
        info = read_tif(input_path)
        if info is None:
            print(f"  Cannot open file: {input_path}")
            return

        data = info['data']
        geotrans = info['geotrans']
        proj = info['proj']
        nodata_raw = info['nodata_raw']
        dtype = info['dtype']
        width = info['width']
        height = info['height']
        cell_size = abs(geotrans[1])

        nodata_val = get_safe_nodata(data.dtype, nodata_raw)
        if nodata_raw is not None and nodata_raw != nodata_val:
            try:
                data[data == nodata_raw] = nodata_val
            except:
                pass

        pixel_count = width * height
        if pixel_count > MAX_PIXELS:
            print(f"  Skipping oversized image: {base_name}, pixel count: {pixel_count}")
            return

        valid_mask = (data != nodata_val) & (~np.isnan(data)) if np.issubdtype(data.dtype, np.floating) \
            else (data != nodata_val)
        unique_vals = np.unique(data[valid_mask & (data != 0)])

        monitor.reset_peak()

        if len(unique_vals) == 0:
            print(f"  {base_name}: No valid pixel values, skipping")
            return

        if len(unique_vals) > 10:
            print(f"  {base_name}: {len(unique_vals)} grades exceed 10, skipping")
            stats_list.append({
                "filename": base_name,
                "processing_path": "-",
                "data_type": str(dtype),
                "resolution(m)": round(cell_size, 2),
                "original_size": f"{width}x{height}",
                "final_size": "-",
                "valid_grades": len(unique_vals),
                "vector_polygons": 0,
                "peak_memory(MB)": 0,
                "elapsed_time(s)": 0,
                "remarks": "No reclassification performed",
            })
            return

        if len(unique_vals) == 1:
            print(f"\n--- {base_name}: Binary image (0 and {unique_vals[0]}) -> Morphological closing ---")
            dist, target_pixels, target_param = calc_morph_dist(pixel_count, cell_size)
            print(f"    Aggregation distance: {dist:.2f}m (resolution x {max(1, round(dist / cell_size))})")

            result = morphological_operation(data, cell_size, nodata_val, dist, 'closing')
            result[data == nodata_val] = nodata_val
            result_geotrans = geotrans
            method_tag = f"morph_{int(dist)}m"
        else:
            print(f"\n--- {base_name}: {len(unique_vals)} grades -> Resampling + SLIC ---")
            resampled, target_res, new_res = resample_by_class(data, cell_size, width, height, nodata_val)
            print(f"    Resampling: {cell_size}m -> {target_res:.2f}m | {width}x{height} -> {resampled.shape[1]}x{resampled.shape[0]}")

            n_seg, spatial_range = get_slic_n_segments(resampled.shape[0] * resampled.shape[1], new_res)
            if n_seg is None:
                print(f"    Cannot match SLIC parameters, skipping")
                return
            print(f"    SLIC: n_segments={n_seg}, spatial_range={spatial_range:.2e}")

            labels = slic_segmentation(resampled, n_seg, nodata_val)
            result = slic_denoise(resampled, labels, nodata_val)
            result[resampled == nodata_val] = nodata_val

            scale = cell_size / new_res
            result_geotrans = (geotrans[0], new_res, 0, geotrans[3], 0, -new_res)
            method_tag = f"res_slic{n_seg}"

        monitor.stop()
        monitor_thread.join()

        out_tif = os.path.join(tif_dir, f"{name_part}_{method_tag}.tif")
        write_tif(result, result_geotrans, proj, dtype, nodata_val, out_tif)
        print(f"    Combined TIF saved: {out_tif}")

        out_png = os.path.join(png_dir, f"{name_part}_{method_tag}.png")
        tif_to_png(result, nodata_val, out_png)
        print(f"    PNG saved: {out_png}")

        print(f"    Vectorizing...")
        valid_check = (result != nodata_val)
        result_vals = np.unique(result[valid_check]) if np.issubdtype(result.dtype, np.floating) else np.unique(result[result != nodata_val])
        print(f"    [DEBUG] result dtype={result.dtype}, nodata_val={nodata_val}, unique_vals={result_vals}")
        features = raster_to_shapes(result, result_geotrans, proj, nodata_val)
        if not features:
            print(f"    Vectorization result is empty, skipping")
            return

        out_shp = os.path.join(shp_dir, f"{name_part}_{method_tag}.shp")
        vectorize_to_shp(features, result_geotrans, proj, out_shp)
        print(f"    Vectorization complete: {out_shp} ({len(features)} polygons)")

        out_hull = os.path.join(hull_dir, f"{name_part}_{method_tag}_hull.shp")
        convex_hull_merge(features, result_geotrans, proj, out_hull)
        print(f"    Convex hull merge complete: {out_hull}")

        duration = time.time() - start_time
        stats_list.append({
            "filename": base_name,
            "processing_path": method_tag,
            "data_type": str(dtype),
            "resolution(m)": round(cell_size, 2),
            "original_size": f"{width}x{height}",
            "final_size": f"{result.shape[1]}x{result.shape[0]}",
            "valid_grades": len(unique_vals),
            "vector_polygons": len(features),
            "peak_memory(MB)": round(monitor.peak_memory, 3),
            "elapsed_time(s)": round(duration, 3),
            "remarks": "-",
        })
        print(f"    Done | Elapsed: {duration:.3f}s")

    except Exception as e:
        print(f"  [Error] {base_name}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if monitor.keep_running:
            monitor.stop()
            monitor_thread.join()


def main():
    global_start = time.time()

    tif_dir = os.path.join(OUTPUT_DIR, 'tif')
    shp_dir = os.path.join(OUTPUT_DIR, 'shp')
    hull_dir = os.path.join(OUTPUT_DIR, 'hull')
    png_dir = os.path.join(OUTPUT_DIR, 'png')

    for d in [tif_dir, shp_dir, hull_dir, png_dir]:
        os.makedirs(d, exist_ok=True)

    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"  tif -> {tif_dir}")
    print(f"  shp -> {shp_dir}")
    print(f"  hull -> {hull_dir}")
    print(f"  png -> {png_dir}")

    all_tif_files = []
    for root, dirs, files in os.walk(INPUT_DIR):
        for f in files:
            if f.lower().endswith('.tif'):
                all_tif_files.append(os.path.join(root, f))

    print(f"\nFound {len(all_tif_files)} TIF files in total")

    stats_list = []
    for i, tif_path in enumerate(all_tif_files):
        print(f"\n[{i+1}/{len(all_tif_files)}] Processing: {os.path.basename(tif_path)}")
        process_single_tif(tif_path, tif_dir, shp_dir, hull_dir, png_dir, stats_list)

    if stats_list:
        df = pd.DataFrame(stats_list)
        report_name = f"progressive_combined_stats_report_{datetime.now().strftime('%m%d_%H%M')}.xlsx"
        report_path = os.path.join(OUTPUT_DIR, report_name)
        df.to_excel(report_path, index=False)
        print(f"\n[Report saved] {report_path}")

    print(f"\nAll done, total elapsed: {(time.time() - global_start) / 60:.2f} minutes")


if __name__ == "__main__":
    main()
