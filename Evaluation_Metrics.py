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

# ====================== Global Constants ======================
# NoData value constant, consistent with readtif function
NODATA_VALUE = -9999
SQRT2 = 1.41421356 # math.sqrt(2)

# ====================== Log Settings ======================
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

# Set up log file
log_file = f"console_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
sys.stdout = Logger(log_file)

# ====================== TIFF Preprocessing: Read TIFF image and convert to grayscale ======================
def read_tif(file_path):
    """
    Read TIFF image using GDAL, supporting classified raster data:
    1. Auto-detect GDAL NoData.
    2. Hard-set 0 values as NoData.
    3. Round floating-point classification values to prevent precision errors.
    """
    dataset = gdal.Open(file_path)
    if not dataset:
        raise FileNotFoundError(f"Failed to open {file_path}")

    band = dataset.GetRasterBand(1)
    nodata_value_gdal = band.GetNoDataValue()
    
    # 1. Core modification: read as float array first for rounding, then convert to int32
    # This avoids the issue where 0.9999... is misidentified as 0 or 1.000001 cannot match 1
    raw_arr = band.ReadAsArray()
    img_arr = np.round(raw_arr).astype(np.int32)
    
    # 2. Build composite NoData mask (merge GDAL defined value and hard 0 value)
    if nodata_value_gdal is not None:
        # Round GDAL NoData value to integer for matching
        gdal_nd_int = int(np.round(nodata_value_gdal))
        nodata_mask = (img_arr == gdal_nd_int) | (img_arr == 0)
    else:
        nodata_mask = (img_arr == 0)
    
    # 3. Unified background value processing
    # Replace all NoData regions (including original 0) with global constant NODATA_VALUE (-9999)
    img_arr[nodata_mask] = NODATA_VALUE
    
    # 4. Extract valid data (subsequent SHE, PD and other metrics will automatically skip NoData)
    valid_data = img_arr[~nodata_mask]
    valid_values = np.unique(valid_data)
    valid_pixels = len(valid_data)
    
    print(f"NoData processing: GDAL values identified and 0 hard-excluded. Total NoData pixels: {np.sum(nodata_mask)}")
    print(f"Valid data: unique class count {len(valid_values)}, valid pixels {valid_pixels}")

    # Get metadata
    max_gray_level = np.max(img_arr) if img_arr.size > 0 else 0
    unique_gray_level = len(valid_values)
    geotransform = dataset.GetGeoTransform()
    pixel_width = abs(geotransform[1])
    pixel_height = abs(geotransform[5])
    
    dataset = None
    
    return img_arr, valid_data, nodata_mask, max_gray_level, unique_gray_level, valid_values, valid_pixels, pixel_width, pixel_height

def calculation_gradient_magnitude(img_arr, nodata_mask):
    """
    Calculate image gradient magnitude, supporting NoData value processing
    :param img_arr: Input image array (NoData values have been replaced with NODATA_VALUE by readtif)
    :param nodata_mask: NoData mask (boolean)
    :return: Gradient magnitude matrix, gradient direction matrix
    """
    # 1. Create zero-value background image
    img_for_grad = img_arr.copy().astype(np.float32) # Avoid modifying original image array
    
    # 2. Replace only NoData regions (-9999) with 0
    img_for_grad[nodata_mask] = 0.0 # Replace NoData regions with 0
    
    # 3. Sobel filter calculation
    sobel_x = cv2.Sobel(img_for_grad, cv2.CV_32F, 1, 0, ksize=3) # Horizontal gradient
    sobel_y = cv2.Sobel(img_for_grad, cv2.CV_32F, 0, 1, ksize=3) # Vertical gradient
    gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2) # Gradient magnitude
    
    # 4. Final result correction
    gradient_magnitude[nodata_mask] = 0.0 # Replace NoData regions with 0

    return gradient_magnitude # Return gradient magnitude matrix


# def variance_of_gradient_magnitude(gradient_magnitude, img_arr=None):
#     """
#     Calculate image gradient magnitude variance GMV, supporting NoData value processing
#     :param gradient_magnitude: Gradient magnitude matrix
#     :param img_arr: Original image array
#     :return: Gradient magnitude variance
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
    Calculate Shannon entropy (SHE) of valid pixel data.
    :param valid_data: One-dimensional valid pixel array returned by read_tif, with NoData values removed
    :return: ent_sha: Shannon entropy
    """
    
    if len(valid_data) == 0:
        return 0.0
    
    # hist, _ = np.histogram(valid_data.ravel(), bins=num_gray_level, density=False) # Use original values to calculate histogram, use value mapping to ensure same spatial distribution produces same results
    # Use actual data range, no value mapping
    #hist, _ = np.histogram(valid_data, bins='auto', density=False)
    """
    Calculate Shannon entropy based on class frequency to avoid the issue where histogram auto-binning causes entropy to be 0
    """
    values, counts = np.unique(valid_data, return_counts=True)
    # When there is only one class, entropy should be 0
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
    Get Gray-Level Co-occurrence Matrix (GLCM), maintaining physical meaning of pixel values, supporting NoData value processing
    :param img_arr: Input image array (NoData values have been replaced with NODATA_VALUE by readtif)
    :param d_x: Offset in x direction
    :param d_y: Offset in y direction
    :param num_gray_level: Number of gray levels (kept for interface compatibility but no longer used)
    :return: ret: Normalized gray-level co-occurrence matrix
    """
    # Add debug information
    unique_values = np.unique(img_arr)
    print(f"GLCM debug - Image unique values: {unique_values}")
    # print(f"GLCM debug - Using global NODATA_VALUE: {NODATA_VALUE}")
    
    if len(unique_values) < 1:
        print("Skipping GLCM calculation: not enough unique pixel values.")
        return np.zeros((1, 1))  # If image has too few gray levels, return a zero matrix

    srcdata = img_arr.copy()
    (height, width) = img_arr.shape

    # Improved gray level processing: based on actual data range, maintaining physical meaning of pixel values
    # Consistent with readtif processing: NoData values have been replaced with NODATA_VALUE
    # Directly use valid data already processed by read_tif to avoid redundant processing
    valid_mask = (srcdata != NODATA_VALUE)
    valid_data = srcdata[valid_mask]
    print(f"GLCM debug - NoData value: {NODATA_VALUE}, mask valid pixels: {np.sum(valid_mask)}/{srcdata.size}")
    
    # Calculate actual data range
    if len(valid_data) > 0:
        actual_min = np.min(valid_data)
        actual_max = np.max(valid_data)
        actual_range = actual_max - actual_min + 1
        
        print(f"GLCM debug - Actual data range: {actual_min} to {actual_max}, levels: {actual_range}")
        # print(f"GLCM debug - Maintaining pixel value physical meaning, no value mapping")
        
        # Ensure consistent data type to avoid precision issues
        if srcdata.dtype != np.int32:
            srcdata = srcdata.astype(np.int32)
        
        # Create GLCM matrix using actual value range
        ret = np.zeros((actual_range, actual_range))
        
        print(f"GLCM debug - GLCM matrix size: {actual_range}x{actual_range}")
        
    else:
        # No valid data
        print("GLCM debug - No valid pixel data")
        return np.zeros((1, 1)) # If no valid pixel data, return zero matrix

    # Calculate number of valid pixel pairs (excluding NoData values)
    valid_pairs = 0
    total_pairs = 0
    skipped_nodata_pairs = 0
    
    for j in range(height - d_y):
        for i in range(width - d_x):
            total_pairs += 1
            val1 = srcdata[j][i]
            val2 = srcdata[j + d_y][i + d_x]
            
            # Skip pixel pairs containing NoData values
            if val1 == NODATA_VALUE or val2 == NODATA_VALUE:
                skipped_nodata_pairs += 1
                continue
            
            # Use original values as indices to maintain physical meaning
            idx1 = val1 - actual_min
            idx2 = val2 - actual_min
            ret[idx1][idx2] += 1.0
            valid_pairs += 1
    
    print(f"GLCM debug - Total pixel pairs: {total_pairs}, valid pixel pairs: {valid_pairs}, skipped nodata pixel pairs: {skipped_nodata_pairs}")

    # Normalize using number of valid pixel pairs
    if valid_pairs > 0:
        ret = ret / float(valid_pairs)
        print(f"GLCM debug - GLCM matrix non-zero element count: {np.sum(ret > 0)}")
    else:
        # If no valid pixel pairs, return zero matrix
        print("GLCM debug - Warning: no valid pixel pairs!")
        ret = np.zeros_like(ret)
    
    print(f"GLCM debug - Gray-level co-occurrence matrix shape: {ret.shape}")
    return ret # Return normalized gray-level co-occurrence matrix


def Glcm_feature_calculate(Glcm):
    """
    Calculate texture features from gray-level co-occurrence matrix (only keep contrast (Con) calculation, other features return 0 to maintain compatibility with existing call sites)
    :param Glcm: Gray-level co-occurrence matrix (numpy array)
    :return: Five texture feature values (Entropy (Ent), Contrast (Con), Angular Second Moment (Asm), Inverse Difference Moment (Idm), Correlation (Cor))
    """
    Ent = 0.0  # Entropy
    Con = 0.0  # Contrast
    Asm = 0.0  # Angular Second Moment / Energy
    Idm = 0.0  # Inverse Difference Moment
    Cor = 0.0  # Correlation

    # Get actual size of GLCM matrix
    num_gray_level = Glcm.shape[0]

    # Calculate matrix total sum, avoid division by zero if necessary
    total = np.sum(Glcm)
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Use original element-wise iteration to calculate contrast (maintain original implementation), do not calculate other features
    for i in range(num_gray_level):
        for j in range(num_gray_level):
            Con += (i - j) * (i - j) * Glcm[i][j] * Glcm[i][j]

    return Ent, Con, Asm, Idm, Cor

def calculate_common_metrics(img, unique_values, valid_pixels=None):
    """
    Calculate common parts of all landscape ecology metrics
    Only calculate truly needed parts to avoid unnecessary computation
    :param img: Input image (NoData values have been replaced with NODATA_VALUE by readtif)
    :param unique_values: Unique class values
    :param valid_pixels: Number of valid pixels (optional, to avoid redundant computation)
    :return: Common computation result dictionary
    """
    num_classes = len(unique_values)
    
    # Maintain original data type to avoid precision loss
    # Ensure consistent data type but do not force conversion to int
    if img.dtype != np.int32:
        img_quantized = img.astype(np.int32)
    else:
        img_quantized = img.copy()
    
    height, width = img_quantized.shape
    total_pixels = height * width
    
    # Calculate number of valid pixels (excluding NoData values)
    if valid_pixels is not None:
        # Use passed-in valid_pixels to avoid redundant computation
        pass
    else:
        # Consistent with readtif processing: NoData values have been replaced with NODATA_VALUE
        valid_pixels = np.sum(img_quantized != NODATA_VALUE)
    
    # Calculate area proportion P_i for each class (needed by CONTAG, AI, SHEI)
    P_i = {}
    for class_value in unique_values:
        pixel_count = np.sum(img_quantized == class_value)
        P_i[class_value] = pixel_count / valid_pixels
    
    return {
        'unique_values': unique_values, # Unique class values
        'num_classes': num_classes, # Number of classes
        'img_quantized': img_quantized, # Quantized image
        'height': height, # Image height
        'width': width, # Image width
        'total_pixels': total_pixels, # Total pixel count
        'valid_pixels': valid_pixels, # Valid pixel count
        'nodata_value': NODATA_VALUE, # NoData value (using global constant)
        'P_i': P_i # Area proportion for each class
    }



def patch_density(img, num_classes=None, valid_pixels=None, pixel_width=None, pixel_height=None):
    """
    Calculate Patch Density (PD) and return patch density and patch count (PN)
    Note: PD is returned in patches/km^2 (default implementation)
    Formula: PD = total_patches / (A_km2) where A_km2 is landscape area in km^2
    :param img: Input image (NoData values have been replaced with NODATA_VALUE by readtif)
    :param num_classes: Number of classes (optional)
    :param valid_pixels: Number of valid pixels (optional, to avoid redundant computation)
    :param pixel_width: Pixel width (meters), used to convert pixel count to area
    :param pixel_height: Pixel height (meters), used to convert pixel count to area
    :return: pd: Patch density (patches/km^2), pn: Total patch count
    """
    # Consistent with readtif processing: NoData values have been replaced with NODATA_VALUE
    unique_values = np.unique(img[img != NODATA_VALUE])
    
    # Calculate common metrics
    common_metrics = calculate_common_metrics(img, unique_values, valid_pixels)
    
    unique_values = common_metrics['unique_values']
    img_quantized = common_metrics['img_quantized']
    height = common_metrics['height']
    width = common_metrics['width']
    valid_pixels = common_metrics['valid_pixels']
    
    # Calculate patch count for each class
    patch_counts = {}
    area_counts = {}
    pixel_counts = {}  # Patch density needs pixel count statistics
    
    for class_value in unique_values:
        # Create binary image
        binary_img = (img_quantized == class_value).astype(np.uint8)
        
        # Count pixels for this class
        pixel_count = np.sum(binary_img)
        pixel_counts[class_value] = pixel_count
        
        # Use connectedComponentsWithStats to calculate connected regions
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_img, connectivity=8)
        patch_counts[class_value] = max(0, num_labels - 1)  # Subtract OpenCV internal background label and ensure non-negative
        
        # Count area of each connected region
        if num_labels > 1:  # There are foreground regions
            areas = stats[1:, cv2.CC_STAT_AREA]  # Skip background (index 0)
            area_counts[class_value] = areas.tolist()
        else:
            area_counts[class_value] = []
    
    # Calculate patch density and total patch count
    total_patches = int(sum(patch_counts.values()))
    pn = total_patches

    # If pixel dimensions not provided, return pn and maintain backward compatibility: pd in patches/pixel
    if pixel_width is None or pixel_height is None:
        pd = total_patches / valid_pixels if valid_pixels > 0 else 0
        return pd, pn

    # Use pixel dimensions to calculate total area and return standard unit patches/km^2
    pixel_area_m2 = float(pixel_width) * float(pixel_height) 
    total_area_m2 = valid_pixels * pixel_area_m2
    if total_area_m2 <= 0:
        pd = 0.0
    else:
        total_area_km2 = total_area_m2 / 1e6
        pd = total_patches / total_area_km2  # patches per km^2
    
    return pd, pn


def total_edge_density(img, valid_pixels, pixel_width, pixel_height):
    """
    Calculate Total Edge Density (TED) using vectorized operations following 8-connectivity rule.
    TED = E / A (meters/square meters)
    Edge E strictly only counts boundaries between two different [non-NODATA classes], and includes external boundaries of valid data.

    :param img: Input image array
    :param valid_pixels: Number of valid pixels (non-NODATA)
    :param pixel_width: Pixel width (meters)
    :param pixel_height: Pixel height (meters)
    :return: ted: Total edge density (meters/square meters)
    """
    rows, cols = img.shape

    # 1. Calculate total valid area (A)
    pixel_area = pixel_width * pixel_height
    total_area = valid_pixels * pixel_area
    
    if total_area == 0:
        return 0.0

    # Mask: valid data is True (1), NODATA is False (0)
    valid_mask = img != NODATA_VALUE 

    # 2. Internal edge length calculation (E_internal) - only count boundaries between two valid classes
    
    # Initialize internal edge count arrays
    h_count = np.zeros((rows, cols - 1), dtype=bool)
    v_count = np.zeros((rows - 1, cols), dtype=bool)
    d1_count = np.zeros((rows - 1, cols - 1), dtype=bool)
    d2_count = np.zeros((rows - 1, cols - 1), dtype=bool)
    
    # --- Axial (horizontal/vertical) edges ---
    
    # Horizontal edges: (left != right) AND (left is valid data) AND (right is valid data)
    h_count = (img[:, :-1] != img[:, 1:]) & valid_mask[:, :-1] & valid_mask[:, 1:]
    
    # Vertical edges: (top != bottom) AND (top is valid data) AND (bottom is valid data)
    v_count = (img[:-1, :] != img[1:, :]) & valid_mask[:-1, :] & valid_mask[1:, :]

    # --- Diagonal edges ---

    # Diagonal 1 (top-left vs bottom-right): (top-left != bottom-right) AND (both are valid data)
    d1_count = (img[:-1, :-1] != img[1:, 1:]) & valid_mask[:-1, :-1] & valid_mask[1:, 1:]
    
    # Diagonal 2 (top-right vs bottom-left): (top-right != bottom-left) AND (both are valid data)
    d2_count = (img[:-1, 1:] != img[1:, :-1]) & valid_mask[:-1, 1:] & valid_mask[1:, :-1]
    
    # Accumulate internal edge length E_internal
    horizontal_edges = np.sum(h_count)
    vertical_edges = np.sum(v_count)
    diag1_edges = np.sum(d1_count)
    diag2_edges = np.sum(d2_count)

    E_internal = (horizontal_edges * pixel_height) + \
                 (vertical_edges * pixel_width) + \
                 ((diag1_edges + diag2_edges) * SQRT2 * pixel_width) # Assuming pixel_width approximately equals pixel_height

    # 3. External edge length calculation (E_external) - only count external boundaries of valid data
    E_external = 0.0

    # Top and bottom edges (horizontal edge length)
    E_external += np.sum(valid_mask[0, :]) * pixel_height  # Number of top valid pixels * edge length
    E_external += np.sum(valid_mask[rows - 1, :]) * pixel_height # Number of bottom valid pixels * edge length

    # Left and right edges (vertical edge length)
    E_external += np.sum(valid_mask[:, 0]) * pixel_width  # Number of left valid pixels * edge length
    E_external += np.sum(valid_mask[:, cols - 1]) * pixel_width # Number of right valid pixels * edge length
            
    # Find number of valid pixels among the four corner points
    valid_corners = 0
    if valid_mask[0, 0]: valid_corners += 1
    if valid_mask[0, cols - 1]: valid_corners += 1
    if valid_mask[rows - 1, 0]: valid_corners += 1
    if valid_mask[rows - 1, cols - 1]: valid_corners += 1

    if pixel_width == pixel_height:
        E_external -= valid_corners * pixel_width

    # 4. Total edge E
    E = E_internal + E_external
    
    # 5. Calculate TED
    ted = E / total_area
    
    return ted

# ====================== Result Output ======================
def calculate_all_complexity(img_path, progress_info=None):
    """
    Calculate all image complexity metrics (no longer computing time, only returning results)
    :param img_path: TIFF image path
    :param progress_info: Progress information (optional)
    :return: Feature value list or None (on error)
    """
    try:
        # Read TIFF image
        img_arr, valid_data, nodata_mask, max_gray_level, unique_gray_level, valid_values, valid_pixels, pixel_width, pixel_height = read_tif(img_path)
        print(f"Image reading completed - Dimensions: {img_arr.shape}, Class count: {unique_gray_level}")

        print(f"[Debug info] Image data type: {img_arr.dtype}")
        print(f"[Debug info] Image unique value count: {len(np.unique(img_arr))}")

        # ================== Only calculate PD: original 6 metrics related computation has been commented out ==================
        gradient_mag = calculation_gradient_magnitude(img_arr, nodata_mask)  # Calculate gradient magnitude matrix
        # vgm = variance_of_gradient_magnitude(gradient_mag, img_arr)         # Gradient magnitude variance (old call)
        vgm = variance_of_gradient_magnitude(gradient_mag, nodata_mask)      # Gradient magnitude variance GMV

        ent_sha = shannon_entropy(valid_data)                                # Shannon entropy SHE

        # 4. GLCM texture features (contrast CON)
        print("Starting GLCM texture feature calculation...")
        glcm_0 = getGlcm(img_arr, 1, 0, unique_gray_level)
        print("Gray-level co-occurrence matrix generation completed")
        # ent_glcm, con, asm, idm, cor = Glcm_feature_calculate(glcm_0)
        _, con, _, _, _ = Glcm_feature_calculate(glcm_0)
        print("GLCM texture feature calculation completed")


        # 6. Landscape ecology metrics
        pd, pn = patch_density(img_arr, unique_gray_level, valid_pixels=valid_pixels, pixel_width=pixel_width, pixel_height=pixel_height)
        ted = total_edge_density(img_arr, valid_pixels, pixel_width, pixel_height)

        # height, width = img_arr.shape
        # total_area_km2 = (width * height * abs(pixel_width * pixel_height)) / 1_000_000
        #print("-" * 30)
        #print(f"[Debug info] Rows and columns: {width} x {height}")
        #print(f"[Debug info] Pixel dimensions: {pixel_width} x {pixel_height}")
        #print(f"[Debug info] Calculated total area (km2): {total_area_km2}")
        print(f"[Debug info] Patch count (PN): {pn}")
        print(f"[Debug info] Final PD value: {pd}")
        print("-" * 30)

        # Clean up memory
        del img_arr
        gc.collect()

        # Assemble results (only return metrics, not time)
        # Original return order: SHE, GMV, CON, PD, PN, TED (deprecated)
        complexity_features = [ent_sha, vgm, con, pd, pn, ted]
        #complexity_features = [con, pn]

        # Only return: PD
        #complexity_features = [pd]

        return complexity_features

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None


# ====================== Start batch processing of TIFF data and output results ========================
def process_dir(intput_path, output_path, complexity_file):
    """
    Process all TIFF files in the specified directory, calculate all features, and directly export results to Excel (no longer writing intermediate txt files)
    :param intput_path: Input data folder path
    :param output_path: Output results folder path
    :param complexity_file: Kept for compatibility but no longer used for txt output
    """
    print(f"Checking directory path: {intput_path}")  # Print path confirmation

    # Check if input directory exists
    if not os.path.exists(intput_path):
        print(f"Input directory does not exist: {intput_path}")
        return

    # Create output directory
    os.makedirs(output_path, exist_ok=True)

    # Traverse all tif files under the specified directory
    tif_files = [f for f in os.listdir(intput_path) if f.endswith('.tif')]

    if not tif_files:
        print("No TIF files found")
        return

    print(f"Found {len(tif_files)} TIF files")

    # Collect results in memory, write to Excel at the end
    results = []

    # Process each file
    for i, filename in enumerate(tif_files, 1):
        file_path = os.path.join(intput_path, filename)
        print(f"\n{'='*50}")
        print(f"Processing file {i}/{len(tif_files)}: {filename}")
        print(f"{'='*50}")

        try:
            progress_info = f"{i}/{len(tif_files)}"
            complexity_features = calculate_all_complexity(file_path, progress_info)

            if complexity_features:
                # complexity_features: [SHE, GMV, CON, PD, PN, TED]
                row = [filename] + complexity_features
                results.append(row)
                print(f"{filename} processing completed")
            else:
                print(f"{filename} processing failed: no result returned")
                #results.append([filename, np.nan,np.nan,np.nan,np.nan,np.nan,np.nan])
                results.append([filename, np.nan])

        except Exception as e:
            print(f"Error processing {filename}: {e}")
            #results.append([filename, np.nan,np.nan,np.nan,np.nan,np.nan,np.nan])
            results.append([filename, np.nan])
            continue

        # Clean up memory after processing each file
        gc.collect()
        print(f"{filename} memory processed")

    # Write results to Excel
    print("\nGenerating Excel file...")
    columns_complexity = ['File Name', 'SHE', 'GMV', 'CON', 'PD', 'PN', 'TED']
    #columns_complexity = ['File Name', 'PD']

    try:
        if len(results) == 0:
            print("No results to write, skipping Excel generation")
        else:
            df = pd.DataFrame(results, columns=columns_complexity)
            # Use passed-in complexity_file name to generate Excel name (if available), otherwise use default name
            try:
                base_name = os.path.basename(complexity_file).split('.')[0]
                excel_name = base_name + '.xlsx' if base_name else 'result.xlsx'
            except Exception:
                excel_name = 'result.xlsx'
            excel_path = os.path.join(output_path, excel_name)
            df.to_excel(excel_path, index=False)
            print(f"Results saved to: {excel_path}")
    except Exception as e:
        print(f"Error generating Excel file: {e}")

    # Close log file and restore standard output
    if hasattr(sys.stdout, 'close'):
        sys.stdout.close()
        sys.stdout = sys.__stdout__
        print(f"Console output saved to: {log_file}")


if __name__ == '__main__':
    # Input tif data path
    # tif_dir_path = r"D:\0-NNU_USE\Desktop\2-Image Generalization\caiyang_newdata"
    tif_dir_path = r"E:\result\SNIC2"

    # Output excel result path
    # output_excel_path = r"D:\0-NNU_USE\Desktop\2-Image Generalization\caiyang_newdata"
    output_excel_path = r"E:\result\SNIC2"
    # Process directory and export results (directly specify final Excel name, no intermediate txt file)
    process_dir(tif_dir_path, output_excel_path, os.path.join(output_excel_path, 'SNIC_results.xlsx'))
