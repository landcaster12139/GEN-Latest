# Spatial Complexity & Information Fidelity Evaluation (Table 6)

This directory contains the exact metric evaluation scripts and recorded parameter configurations used to compute **Table 6** (spatial complexity and information fidelity across 11 processing methods on the independent 100-EDR test set).

## File Inventory

| File | Description |
| :--- | :--- |
| `栅格综合指标计算_可比性修正版1103.py` | Standalone evaluation script computing 6 spatial complexity metrics (`SHE`, `GMV`, `CON`, `PD`, `PN`, `TED`) and 4 information fidelity metrics (`mIoU`, `AD (%)`, highest-level omission rates `Strict`/`Relative`, and `ASSD (m)`) across all 11 methods. |
| `栅格指标_失败补算版.py` | Repair and merge script that resolves NoData/`255` interpretation failures on the initial run without altering output GeoTIFFs and produces the final merged Table 6 metrics. |
| `configs/metrics_run_config.json` | Recorded parameter configuration and 1,097-raster input manifest for the full 11-method metric run (`ALLOW_REPROJECTION = False`). |
| `configs/metrics_repair_config.json` | Recorded parameter configuration for the NoData/`255` repair pass (`05_自适应开闭运算`, `06_自适应闭运算`). |
