import os
import numpy as np
import rasterio
import glob
import gc
import tempfile
import shutil
from skimage.segmentation import slic


# ===================== [Parameter Configuration] =====================

FOLDER_PARAMS = {
    r"E:\案例": [100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
}
INPUT_OUTPUT_PAIRS = [
    (r"E:\案例", r"E:\案例\result_SLIC")
]

COMPACTNESS = 5
MAX_GRAY_LEVELS = 99
MAX_PIXELS = 1000000000
NODATA_VALUE = -9999

os.environ['GDAL_CACHEMAX'] = '512'
# ==========================================================

def get_params_by_folder(folder_path):
    for folder, params in FOLDER_PARAMS.items():
        if folder_path.startswith(folder) or folder.startswith(folder_path):
            return params
    print(f"Warning: Folder {folder_path} is not in FOLDER_PARAMS, skipping processing")
    return None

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
        height, width = image.shape
        valid_mask = (image != self.nodata_value) & (~np.isnan(image))
        image_for_slic = image.copy()
        image_for_slic[~valid_mask] = 0.0
        image_3ch = np.stack([image_for_slic, image_for_slic, image_for_slic], axis=-1)

        labels_full = slic(
            image_3ch,
            n_segments=self.n_segments,
            compactness=self.compactness,
            sigma=0,
            start_label=0,
            enforce_connectivity=True,
            channel_axis=-1
        )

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

def process_single_file(input_path, output_path, n_segments):
    image = None
    labels = None
    output_array = None

    try:
        with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp_file:
            tmp_path = tmp_file.name

        try:
            with rasterio.open(input_path) as src:
                processor = SNICProcessor(n_segments, COMPACTNESS, MAX_GRAY_LEVELS, NODATA_VALUE, MAX_PIXELS)
                is_ok, _ = processor.check_image_size(src.shape)
                if not is_ok:
                    return False, "Skipped - image too large"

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

                with rasterio.open(tmp_path, 'w', **profile) as dst:
                    dst.write(output_array.astype(np.float32), 1)

            if os.path.exists(output_path):
                os.remove(output_path)
            shutil.copy2(tmp_path, output_path)

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        del image, labels, output_array
        gc.collect()
        return True, "Success"
    except Exception as e:
        print(f"Error processing file {input_path}: {str(e)}")
        if 'image' in locals():
            del image
        if 'labels' in locals():
            del labels
        gc.collect()
        return False, f"Error: {str(e)}"

def main():
    for input_path, output_base in INPUT_OUTPUT_PAIRS:
        if not os.path.exists(input_path):
            print(f"Path does not exist, skipping: {input_path}")
            continue

        os.makedirs(output_base, exist_ok=True)
        files = glob.glob(os.path.join(input_path, "*.tif"))

        print(f"\nProcessing folder: {input_path} ({len(files)} files)")

        param_list = get_params_by_folder(input_path)
        if param_list is None:
            continue

        for f_path in files:
            fname = os.path.basename(f_path)
            name_part, ext_part = os.path.splitext(fname)

            for n in param_list:
                print(f"  -> {fname} | n_segments={n}", end=" ")
                out_file_path = os.path.join(output_base, f"{name_part}_snic{n}{ext_part}")
                success, status = process_single_file(f_path, out_file_path, n)
                print(f"| {status}")
                gc.collect()

    print("\nAll done")

if __name__ == "__main__":
    main()
