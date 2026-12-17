# GEN-Latest

Raster data generalization toolkit for landscape ecological assessment. Provides adaptive and batch processing for morphological operations, resampling, and SLIC superpixel segmentation on classified GeoTIFF data.

## Modules

| Module | Description |
|--------|-------------|
| `Auto_Mor.py` | Adaptive morphological closing. Automatically computes aggregation distance via log-quadratic fitting, with peak memory and runtime monitoring. |
| `Auto_Res.py` | Adaptive resampling. Computes target resolution using power-law scaling, supports degree-based coordinates. |
| `Auto_SLIC.py` | Adaptive SLIC superpixel segmentation. Selects `n_segments` based on spatial range thresholds. |
| `Batch_Mor.py` | Batch morphological processing with user-defined parameter lists for multi-parameter experiments. |
| `Batch_Res.py` | Batch resampling with user-defined target resolution lists. |
| `Batch_SLIC.py` | Batch SLIC segmentation with user-defined `n_segments` lists. |
| `Gen_progressive.py` | Full pipeline: auto-classifies input, applies resampling or morphological closing + SLIC, then vectorizes to SHP, generates convex hull, and outputs PNG visualizations. |
| `Evaluation_Metrics.py` | Computes landscape complexity metrics: Shannon Entropy (SHE), Gradient Magnitude Variance (GMV), GLCM Contrast (CON), Patch Density (PD), Patch Number (PN), and Total Edge Density (TED). |

## Requirements

- Python >= 3.8
- See `requirements.txt` for dependencies

```bash
pip install -r requirements.txt
```

## Usage

Each module is run independently. Edit the parameter configuration section at the top of each script before running:

```bash
python Auto_Mor.py
python Auto_Res.py
python Auto_SLIC.py
python Batch_Mor.py
python Batch_Res.py
python Batch_SLIC.py
python Gen_progressive.py
python Evaluation_Metrics.py
```

**Input format:** Single-band classified GeoTIFF (integer pixel values representing land-use/land-cover classes, 0 or NoData for background).

## Benchmark & Evaluation (Table 6)

The scripts and recorded parameter configurations used to compute **Table 6** (spatial complexity and information fidelity metrics across 11 processing methods on the independent 100-EDR test set) are archived in [`benchmark_evaluation/`](benchmark_evaluation/README.md).

## License

This repository is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See the [LICENSE](LICENSE) file for details.

This license is applied in compliance with the journal's Open Data policy, permitting free reuse of all data and materials supporting the paper.
