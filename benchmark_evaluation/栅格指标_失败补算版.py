# -*- coding: utf-8 -*-
"""独立计算多个分类栅格方法的6项复杂度指标和4项质量指标，不执行概化算法。"""
from __future__ import annotations

# ================= 参数设置（运行前修改这里） =================
REFERENCE_DIR = r'E:\测试集100\testdataset100' # 原图目录
METHOD_ROOT = r'E:\GEN_test_results'  # 方法结果父目录
METHOD_DIRS = None  # 指定目录列表，如 [r'E:\结果\M1']；None 自动发现
METHOD_NAMES = None  # 子目录名称列表，如 ['M1', 'M2']；None 全部
OUTPUT_DIR = 'E:/'  # 输出目录
IMAGE_IDS = None  # 编号列表，如 ['0001', '0002']；None 全部
MAX_FILES_PER_METHOD = 0  # 每方法最多张数，0 不限
PREDICTION_CRS = []  # 如 ['M1=EPSG:3395']
USE_DEFAULT_CRS_OVERRIDE = False  # 指定方法默认按 EPSG:3395 解释
ALLOW_REPROJECTION = False  # 允许跨 CRS 重投影
# 命令行参数仍可覆盖这些默认设置。
# ============================================================


import argparse
from contextlib import redirect_stdout
from datetime import datetime
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import rasterio


# Embedded copies of the supplied metric scripts keep this program standalone.
import types as _types
def _load_embedded(name, source):
    module = _types.ModuleType(name)
    module.__file__ = __file__
    sys.modules[name] = module
    exec(compile(source, '<embedded:' + name + '>', 'exec'), module.__dict__)
    return module
quality = _load_embedded("standalone_quality", r'''
# -*- coding: utf-8 -*-
"""统一分类栅格质量评价 v1.0.2，Python 3.10+。

pip install numpy scipy rasterio openpyxl
python raster_quality_unified.py --audit-only
python raster_quality_unified.py --methods M1_majority M6_lzw --ids 0001 0002
python raster_quality_unified.py

默认只读 E:\\基线方法results；Excel直接写到E盘根目录，文件名带时间戳。
CSV、日志和临时文件写到E盘根目录下本次质量评价明细文件夹。
不改变 TIFF，不修正 CRS/类别，不用 LZW 代替原图，不复用旧 Excel。
按用户确认，默认将 M9_progressive 的输出 CRS 按 EPSG:3395 解释。
只改变评价时采用的源 CRS，既不移动坐标也不改写 TIFF。
--no-default-crs-override 可关闭此默认设置；其他跨 CRS 默认拒绝。
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime
import gc
import hashlib
import json
import math
import platform
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

try:
    import numpy as np
    import scipy
    from scipy.ndimage import binary_erosion, distance_transform_edt
    from scipy.spatial import cKDTree
    import rasterio
    from rasterio.crs import CRS
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import Resampling, transform_bounds
    from rasterio.windows import Window
    import openpyxl
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError as exc:
    raise SystemExit(f"缺少依赖 {exc}。请运行: python -m pip install numpy scipy rasterio openpyxl")

VERSION = '1.0.2'
LEVELS = (1, 2, 3, 4, 5, 6)
NO_REF = '未定义：原图无此等级'
NO_UNION = '不适用：双方均无此等级'
NO_BOUNDARY = '未定义：单方缺少该等级边界'
NO_COMPARABLE = '未定义：没有双侧可比等级'
METRICS = ('平均面积绝对相对偏差_pct', 'mIoU', '最高等级像元漏失率_pct', '平均标准ASSD_m')


def windows(shape, size=1024):
    for y in range(0, shape[0], size):
        for x in range(0, shape[1], size):
            yield (slice(y, min(y+size, shape[0])), slice(x, min(x+size, shape[1])))


def index_tiffs(folder: Path):
    """按文件名开头四位编号配对；重复、含糊和缺失均不静默跳过。"""
    if not folder.is_dir():
        raise FileNotFoundError(f'输入目录不存在: {folder}')
    result = {}
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.tif', '.tiff'):
            continue
        match = re.match(r'^(\d{4})(?!\d)', path.stem)
        if not match:
            raise ValueError(f'文件名必须以四位编号开头: {path.name}')
        key = match.group(1)
        if key in result:
            raise ValueError(f'重复编号 {key}: {result[key]} / {path}')
        result[key] = path
    if not result:
        raise ValueError(f'没有找到 TIFF: {folder}')
    return result


def classes_from_masked(raw, label='raster'):
    values = np.asarray(raw.data)
    masked = np.ma.getmaskarray(raw)
    finite = np.isfinite(values)
    # 浮点 NaN/Inf 作为缺失；其他非背景、非1..6值必须报错，不能四舍五入。
    bad = (~masked) & finite & (~np.isin(values, (0, *LEVELS)))
    if bad.any():
        examples = np.unique(values[bad])[:12].tolist()
        raise ValueError(f'{label}: 非法类别 {examples}；仅允许0背景、1..6和NoData，不自动重分类')
    available = (~masked) & finite
    arr = np.zeros(values.shape, np.uint8)
    grade = available & np.isin(values, LEVELS)
    arr[grade] = values[grade].astype(np.uint8)
    return arr, available


def geometry(ds, label):
    if ds.count != 1 or ds.crs is None:
        raise ValueError(f'{label}: 要求单波段且具有CRS')
    t = ds.transform
    if not all(math.isfinite(v) for v in tuple(t)):
        raise ValueError(f'{label}: 非有限仿射变换')
    if abs(t.b) > 1e-12 or abs(t.d) > 1e-12 or t.a <= 0 or t.e >= 0:
        raise ValueError(f'{label}: 本版要求正北向、无旋转、x步长正而y步长负的栅格')


def reference_spacing(ds):
    geometry(ds, '原图')
    if not ds.crs.is_projected:
        raise ValueError('原图必须使用投影坐标系；经纬度不能直接标注平方米/米')
    factor = float(ds.crs.linear_units_factor[1])
    spacing = (abs(ds.transform.e)*factor, abs(ds.transform.a)*factor)
    if min(spacing) <= 0:
        raise ValueError('像元尺寸必须为正')
    return spacing, factor


def inspect_pair(ref, pred, method, image_id, override=None, allow_reprojection=False):
    spacing, factor = reference_spacing(ref)
    geometry(pred, '方法输出')
    effective = CRS.from_user_input(override) if override else pred.crs
    bounds = transform_bounds(effective, ref.crs, *pred.bounds, densify_pts=21)
    rb = ref.bounds
    inter = max(0., min(rb.right,bounds[2])-max(rb.left,bounds[0])) * max(0.,min(rb.top,bounds[3])-max(rb.bottom,bounds[1]))
    bbox_coverage = inter / ((rb.right-rb.left)*(rb.top-rb.bottom))
    same_origin = math.isclose(ref.transform.c,pred.transform.c,abs_tol=1e-6,rel_tol=0) and math.isclose(ref.transform.f,pred.transform.f,abs_tol=1e-6,rel_tol=0)
    same_grid = effective == ref.crs and ref.shape == pred.shape and ref.transform == pred.transform
    mismatch = ref.crs != effective
    status = '需显式允许跨CRS重投影' if mismatch and not allow_reprojection else ('CRS覆盖设置已显式启用' if override else '通过')
    return {
        '方法':method,'影像ID':image_id,'状态':status,
        '原图文件':ref.name,'方法文件':pred.name,
        '原图CRS':str(ref.crs),'输出声明CRS':str(pred.crs),'评价采用输出CRS':str(effective),
        '显式CRS覆盖':bool(override),'声明CRS不同':ref.crs != pred.crs,
        '同数值左上角':same_origin,'同格网':same_grid,
        '原图行数':ref.height,'原图列数':ref.width,'输出行数':pred.height,'输出列数':pred.width,
        '原图仿射变换':json.dumps(tuple(ref.transform)), '输出仿射变换':json.dumps(tuple(pred.transform)),
        '原图NoData':str(ref.nodata),'输出NoData':str(pred.nodata),
        '原图行间距_m':spacing[0],'原图列间距_m':spacing[1],
        '输出包围盒覆盖原图比例_仅几何诊断':bbox_coverage,
        '距离性质':'原图投影平面距离；非地表测地距离',
        '警告':'CRS不同且坐标原点相同，需核查生成历史' if ref.crs != pred.crs and same_origin else '',
    }, effective, spacing


def prepare_arrays(ref, pred, effective_crs, temp, allow_reprojection):
    r = g = None
    try:
        """逐块读取与最近邻对齐；中间数组落盘，避免完整float64影像。"""
        r = np.memmap(temp/'reference.bin',mode='w+',dtype=np.uint8,shape=ref.shape)
        g = np.memmap(temp/'prediction.bin',mode='w+',dtype=np.uint8,shape=ref.shape)
        native_hist = np.zeros(7,np.int64)
        # 先检查整个原生输出，不能让对齐到原图之外的非法值悄悄消失。
        for sl in windows(pred.shape):
            raw = pred.read(1,window=Window.from_slices(*sl),masked=True)
            arr, _ = classes_from_masked(raw,'方法输出')
            native_hist += np.bincount(arr.ravel(),minlength=7)
        same = effective_crs == ref.crs and ref.shape == pred.shape and ref.transform == pred.transform
        if effective_crs != ref.crs and not allow_reprojection:
            raise ValueError('CRS不同，默认拒绝计算。先核查是否误标；真正重投影请显式 --allow-reprojection')
        available_on_domain = 0
        with ExitStack() as stack:
            if same:
                aligned = pred
            else:
                aligned = stack.enter_context(WarpedVRT(
                    pred,src_crs=effective_crs,crs=ref.crs,transform=ref.transform,
                    width=ref.width,height=ref.height,resampling=Resampling.nearest,
                    dtype='float32',nodata=255,warp_mem_limit=64,
                ))
            for sl in windows(ref.shape):
                win = Window.from_slices(*sl)
                rb, _ = classes_from_masked(ref.read(1,window=win,masked=True),'原图')
                # VRT 255 是目的格网无覆盖哨兵，必须作为掩膜，不是新类别。
                raw = aligned.read(1,window=win,masked=True)
                gb, available = classes_from_masked(raw,'对齐输出')
                valid = rb > 0
                available_on_domain += int((available & valid).sum())
                gb[~valid] = 0
                r[sl] = rb; g[sl] = gb
        r.flush();g.flush()
        return r,g,native_hist,available_on_domain
    except BaseException:
        for array in (r, g):
            if isinstance(array, np.memmap) and not array._mmap.closed:
                array._mmap.close()
        raise


def confusion_counts(r,g):
    matrix = np.zeros((7,7),np.int64)
    for sl in windows(r.shape):
        a,b = r[sl],g[sl]
        valid = a > 0
        codes = a[valid].astype(np.int64)*7+b[valid]
        matrix += np.bincount(codes,minlength=49).reshape(7,7)
    return matrix


def categorical_metrics(matrix, pixel_area_m2):
    """四指标中的前三项和逐等级信息；最高等级固定于原图原位置。"""
    nr = matrix.sum(axis=1); ng = matrix.sum(axis=0)
    if nr[1:].sum() == 0:
        raise ValueError('原图没有1..6级有效像元')
    h = int(np.flatnonzero(nr[1:])[-1]+1)
    levels=[]; abs_bias=[]; ious=[]
    for k in LEVELS:
        a,b,i = int(nr[k]),int(ng[k]),int(matrix[k,k])
        union=a+b-i
        bias = (b-a)/a*100. if a else NO_REF
        iou = i/union if union else NO_UNION
        if a:abs_bias.append(abs(bias))
        if union:ious.append(iou)
        status = '双侧存在' if a and b else ('双方均无此等级' if not (a or b) else ('原图有而输出消失' if a else '输出新增等级'))
        levels.append({'等级':k,'原图像元数':a,'对齐输出像元数':b,'原位交集像元数':i,'并集像元数':union,
                       '原图投影面积_km2':a*pixel_area_m2/1e6,'输出投影面积_km2':b*pixel_area_m2/1e6,
                       '有符号面积相对偏差_pct':bias,'IoU':iou,
                       '该等级像元漏失率_pct':(a-i)/a*100. if a else NO_REF,
                       '该等级像元误增率_pct':(b-i)/b*100. if b else '未定义：输出无此等级',
                       '标准ASSD_m':NO_BOUNDARY if a or b else NO_UNION,'类别状态':status})
    result={'平均面积绝对相对偏差_pct':float(np.mean(abs_bias)),'mIoU':float(np.mean(ious)),
            '最高等级像元漏失率_pct':(int(nr[h])-int(matrix[h,h]))/int(nr[h])*100.,
            '原图实际最高等级':h,'最高等级原图像元数':int(nr[h]),'最高等级原位保留像元数':int(matrix[h,h]),
            '原图有效像元数':int(nr[1:].sum()),'无等级输出像元数':int(ng[0]),
            '面积偏差平均等级数':len(abs_bias),'mIoU平均等级数':len(ious),
            '原图有效域内像元准确率':float(np.trace(matrix)/nr[1:].sum()),
            '原图存在而输出消失等级数':sum(x['原图像元数']>0 and x['对齐输出像元数']==0 for x in levels)}
    return result,levels


def boundary_to_memmap(classes, grade, path, block=1024):
    out=np.memmap(path,mode='w+',dtype=np.bool_,shape=classes.shape)
    height,width=classes.shape; count=0
    for sl in windows(classes.shape,block):
        y,x=sl; y0,x0=max(0,y.start-1),max(0,x.start-1)
        y1,x1=min(height,y.stop+1),min(width,x.stop+1)
        a=classes[y0:y1,x0:x1]==grade
        boundary=a & ~binary_erosion(a,structure=np.ones((3,3),bool),border_value=0)
        core=boundary[y.start-y0:y.stop-y0,x.start-x0:x.stop-x0]
        out[sl]=core;count+=int(core.sum())
    out.flush()
    return out,count


def _points(mask,spacing,y=0,x=0):
    p=np.argwhere(mask).astype(np.float64)
    p += (y,x);p *= spacing
    return p


def nearest_sum_tiled(target,queries,spacing,target_count,tree_limit=250000,block=256):
    """精确最近距离；大边界局部搜索并用外窗距离下界验证，不抽样。"""
    total=0.; height,width=target.shape
    tree=cKDTree(_points(target,spacing)) if target_count<=tree_limit else None
    for sl in windows(queries.shape,block):
        y,x=sl
        qmask=queries[sl]
        if not qmask.any():continue
        q=_points(qmask,spacing,y.start,x.start)
        if tree is not None:
            total += float(tree.query(q,k=1,eps=0,workers=1)[0].sum());continue
        halo=16
        while True:
            y0,x0=max(0,y.start-halo),max(0,x.start-halo)
            y1,x1=min(height,y.stop+halo),min(width,x.stop+halo)
            part=target[y0:y1,x0:x1]
            n=int(part.sum())
            if n>1_000_000:
                # 极端稠密且远离查询点时，按目标块遍历求最小距离，仍为精确值。
                best=np.full(len(q),np.inf)
                for ts in windows(target.shape,512):
                    sub=target[ts]
                    if sub.any():
                        local=cKDTree(_points(sub,spacing,ts[0].start,ts[1].start))
                        best=np.minimum(best,local.query(q,k=1,eps=0,workers=1)[0])
                total += float(best.sum());break
            if n:
                local=cKDTree(_points(part,spacing,y0,x0))
                d=local.query(q,k=1,eps=0,workers=1)[0]
                # 所有窗外目标至少距离查询核心 halo*min(spacing)。
                if d.max() <= halo*min(spacing) or (y0==0 and x0==0 and y1==height and x1==width):
                    total+=float(d.sum());break
            halo*=2
    return total


def assd_from_boundaries(a,b,na,nb,spacing,edt_max_pixels=4_000_000):
    if not na or not nb:return None
    if np.array_equal(a,b):return 0.
    if a.size<=edt_max_pixels:
        d=distance_transform_edt(~b,sampling=spacing)
        value=float(d[a].sum());del d
        d=distance_transform_edt(~a,sampling=spacing)
        value+=float(d[b].sum());del d
    else:
        # 共享边界点距离为0；只查询其他边界点，分母仍包括全部点。
        only_a=np.asarray(a & ~b);only_b=np.asarray(b & ~a)
        value=nearest_sum_tiled(b,only_a,spacing,nb)+nearest_sum_tiled(a,only_b,spacing,na)
    return value/(na+nb)


def evaluate_open_pair(ref,pred,effective,spacing,temp,allow_reprojection,skip_assd=False):
    r=g=ba=bb=None
    try:
        r,g,hist,available=prepare_arrays(ref,pred,effective,temp,allow_reprojection)
        matrix=confusion_counts(r,g)
        stats,levels=categorical_metrics(matrix,spacing[0]*spacing[1])
        stats['输出原生0至6类像元数']=json.dumps(hist.tolist())
        stats['对齐后有数据覆盖原图有效域比例']=available/stats['原图有效像元数']
        stats['对齐后1至6级覆盖原图有效域比例']=1.-stats['无等级输出像元数']/stats['原图有效像元数']
        assds=[]
        for row in levels:
            if not row['原图像元数'] or not row['对齐输出像元数']:continue
            if skip_assd:
                row['标准ASSD_m']='未计算：显式启用skip-assd';continue
            k=row['等级']
            ba,na=boundary_to_memmap(r,k,temp/'boundary_ref.bin')
            bb,nb=boundary_to_memmap(g,k,temp/'boundary_pred.bin')
            value=assd_from_boundaries(ba,bb,na,nb,spacing)
            row['标准ASSD_m']=value
            row['原图边界像元数']=na;row['输出边界像元数']=nb
            assds.append(value)
            # 关闭映射后再复用临时路径，兼容Windows文件占用规则。
            ba._mmap.close();bb._mmap.close();ba=bb=None
        stats['平均标准ASSD_m']=float(np.mean(assds)) if assds else ('未计算：显式启用skip-assd' if skip_assd else NO_COMPARABLE)
        stats['ASSD有效等级数']=len(assds)
        stats['ASSD单方缺失等级数']=sum(bool(x['原图像元数']) != bool(x['对齐输出像元数']) for x in levels)
        return stats,levels,matrix
    finally:
        for arr in (ba,bb,r,g):
            if isinstance(arr,np.memmap) and not arr._mmap.closed:arr._mmap.close()
        gc.collect()


def _number(v):
    return isinstance(v,(float,int,np.floating,np.integer)) and not isinstance(v,(bool,np.bool_)) and math.isfinite(float(v))


def summarise(records,methods,expected):
    rows=[]
    for method in methods:
        group=[r for r in records if r['方法']==method and r['状态']=='成功']
        for key in METRICS:
            nums=[float(r[key]) for r in group if _number(r.get(key))]
            q=np.percentile(nums,[25,50,75]) if nums else [None]*3
            rows.append({'方法':method,'指标':key,'预期影像数':expected,'成功影像数':len(group),'指标有效影像数':len(nums),
                         '均值':float(np.mean(nums)) if nums else '无有效值','中位数':q[1] if nums else '无有效值',
                         'Q1':q[0] if nums else '无有效值','Q3':q[2] if nums else '无有效值',
                         'IQR':float(q[2]-q[0]) if nums else '无有效值',
                         '最小值':min(nums) if nums else '无有效值','最大值':max(nums) if nums else '无有效值'})
    return rows


def write_csv(path,rows):
    if not rows:return
    headers=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=headers);writer.writeheader();writer.writerows(rows)


def export_workbook(path,records,details,audits,issues,summaries,confusions,run_info):
    wb=Workbook();wb.remove(wb.active)
    def table(name,rows,headers=None):
        ws=wb.create_sheet(name[:31])
        headers=headers or list(dict.fromkeys(k for row in rows for k in row))
        if not headers:headers=['说明'];rows=[{'说明':'无记录'}]
        ws.append(headers)
        for row in rows:
            values=[]
            for h in headers:
                v=row.get(h,'不适用')
                if isinstance(v,np.generic):v=v.item()
                values.append(v)
            ws.append(values)
        for c in ws[1]:
            c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='254B6B')
            c.alignment=Alignment(wrap_text=True,vertical='center')
            ws.column_dimensions[c.column_letter].width=28 if len(headers)<6 else 23
        ws.row_dimensions[1].height=42;ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value,float):c.number_format='0.000000'
        return ws
    table('方法汇总',summaries)
    method_names=list(dict.fromkeys(r['方法'] for r in records))
    common=['影像ID',*METRICS,'原图实际最高等级','ASSD有效等级数','ASSD单方缺失等级数','状态','CRS覆盖说明','错误说明']
    used=set()
    for method in method_names:
        name=re.sub(r'[\\/*?:\[\]]','_',method)[:31]
        if name in used:raise ValueError('方法名截断后造成工作表重名')
        used.add(name);table(name,[r for r in records if r['方法']==method],common)
    table('逐等级指标',details)
    table('完整逐图信息',records)
    table('空间与配对核查',audits)
    table('问题记录',issues or [{'说明':'无问题记录'}])
    table('方法汇总混淆计数',confusions)
    notes=[
        ('四项主指标','面积绝对相对偏差、mIoU、原图实际最高等级像元漏失率、标准ASSD。'),
        ('有效域','原图掩膜有效且值为1..6。原图0/NoData排除。输出变0、NoData或无覆盖时仍在分母内计为损失。'),
        ('面积偏差','每类有符号偏差=(输出数-原图数)/原图数*100%；主表取原图存在类别的绝对值均值。新增类别另列，mIoU会惩罚新增类别。'),
        ('mIoU','对原图有效域内至少一方存在的1..6类取IoU等权平均；双方均无的类不计入。'),
        ('最高等级漏失','h为每张原图实际最高等级；在原图h位置统计输出不是h的比例。不能用总面积差代替，新增h像元不能抵消原位损失。'),
        ('ASSD定义','8邻域内部边界；两方向最近边界点距离总和/两侧全部边界点数。逐类计算后对双侧存在的类等权平均。'),
        ('ASSD单位','原图投影线性单位乘CRS到米系数。是投影平面距离，不是经过变形改正的地表测地距离。'),
        ('ASSD缺类','单方缺类时该类标准ASSD未定义；双侧均无时不适用。主表始终同时报告有效类数和单方缺类数，不用对角线冒充标准ASSD。'),
        ('投影面积','面积_km2为原图投影平面像元面积；EPSG:3395存在地图变形，不等于等积或椭球地表面积。'),
        ('汇总','方法均值是成功影像等权均值，有效n另列；不是跨影像面积加权。失败项不填0。'),
        ('CRS策略','按用户确认默认将M9_progressive按EPSG:3395解释；不改写TIFF。其他跨CRS默认拒绝。有效CRS覆盖配置保存在运行信息和逐图说明中。'),
        ('审计模式','audit-only只检查空间元数据和配对，不生成质量指标。skip-assd仅用于试运行，不能作为四指标完整结果。'),
    ]
    table('指标定义',[{'项目':a,'说明':b} for a,b in notes])
    table('运行信息',[{'项目':k,'内容':json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else str(v)} for k,v in run_info.items()])
    wb.save(path)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=Path(r'E:\基线方法results'))
    p.add_argument('--reference',type=Path,help='原图目录；默认自动选择root下唯一gen开头目录')
    p.add_argument('--methods',nargs='+',help='方法子目录名；默认root下所有M数字开头目录')
    p.add_argument('--output',type=Path,help='可自定义全套结果新目录；省略时Excel直接输出到E盘根目录，明细另建时间戳目录')
    p.add_argument('--ids',nargs='+',help='例如0001 0002 0500')
    p.add_argument('--max-pairs',type=int,help='各方法只取前N张；运行信息明确标为试运行')
    p.add_argument('--prediction-crs',action='append',default=[],metavar='METHOD=EPSG:CODE',help='明确确认误标后才使用；可以重复')
    p.add_argument('--no-default-crs-override',action='store_true',help='关闭已确认的M9=EPSG:3395默认设置，恢复仅按文件声明检查')
    p.add_argument('--allow-reprojection',action='store_true',help='明确按声明进行跨CRS重投影；不表示已排除CRS误标')
    p.add_argument('--audit-only',action='store_true',help='仅检查配对与空间元数据，不计算指标')
    p.add_argument('--skip-assd',action='store_true',help='试运行时跳过耗时ASSD，结果会标注未计算')
    args=p.parse_args(argv)
    if args.max_pairs is not None and args.max_pairs<=0:p.error('max-pairs须大于0')
    root=args.root.resolve()
    reference=args.reference
    if reference is None:
        candidates=[x for x in root.iterdir() if x.is_dir() and x.name.lower().startswith('gen')]
        if len(candidates)!=1:p.error('gen目录必须唯一；请显式指定 --reference')
        reference=candidates[0]
    reference=reference.resolve();refs=index_tiffs(reference)
    names=args.methods or sorted([x.name for x in root.iterdir() if x.is_dir() and re.match(r'^M\d',x.name,re.I)],key=lambda s:tuple(int(n) if n.isdigit() else n for n in re.split(r'(\d+)',s)))
    if not names:p.error('未发现M数字开头的方法目录')
    if len(names)!=len(set(names)):p.error('方法名重复')
    overrides={}
    for value in args.prediction_crs:
        name,sep,crs=value.partition('=')
        if not sep or name not in names:p.error('prediction-crs格式应为已选METHOD=EPSG:CODE')
        if name in overrides:p.error('同一方法重复CRS覆盖')
        CRS.from_user_input(crs);overrides[name]=crs
    if not args.no_default_crs_override and 'M9_progressive' in names:
        overrides.setdefault('M9_progressive','EPSG:3395')
    if overrides:
        print('评价采用的输出CRS覆盖（不改写TIFF）: '+json.dumps(overrides,ensure_ascii=False),flush=True)
    ids=sorted(refs)
    if args.ids:
        requested={str(s).zfill(4) for s in args.ids}
        if requested-set(refs):p.error(f'原图不存在这些ID: {sorted(requested-set(refs))}')
        ids=sorted(requested)
    if args.max_pairs:ids=ids[:args.max_pairs]
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    out=(args.output or Path('E:/')/f'质量评价明细_{stamp}').resolve()
    workbook_path=(out/'统一栅格质量评价.xlsx' if args.output else Path('E:/')/f'栅格概化质量评价结果_{stamp}.xlsx').resolve()
    if workbook_path.exists():p.error('Excel输出文件已存在；请稍后重试，以免覆盖已有结果')
    if out.exists():p.error('输出目录已存在；请指定新目录，以免混合不同运行结果')
    for folder in [reference,*[root/n for n in names]]:
        resolved=folder.resolve()
        if out==resolved or resolved in out.parents:p.error('输出目录不能在任何输入方法或原图目录内')
    out.mkdir(parents=True)
    scratch=out/'_scratch';scratch.mkdir()
    records=[];details=[];audits=[];issues=[];totals={n:np.zeros((7,7),np.int64) for n in names}
    start=time.time()
    run_info={'version':VERSION,'开始时间':datetime.now().isoformat(),'root':str(root),'reference':str(reference),'methods':names,
              'Excel输出':str(workbook_path),'明细输出':str(out),
              'selected_ids':ids,'crs_overrides':overrides,'allow_reprojection':args.allow_reprojection,
              'audit_only':args.audit_only,'skip_assd':args.skip_assd,'试运行':bool(args.ids or args.max_pairs),
              'Python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'rasterio':rasterio.__version__,'GDAL':rasterio.__gdal_version__,'openpyxl':openpyxl.__version__,
              '脚本SHA256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'run_config.json').write_text(json.dumps(run_info,ensure_ascii=False,indent=2),encoding='utf8')
    try:
        for method in names:
            try:preds=index_tiffs(root/method)
            except Exception as exc:
                preds={};issues.append({'方法':method,'影像ID':'全部','类型':'输入索引错误','说明':str(exc)})
            for key in sorted(set(preds)-set(refs)):
                issues.append({'方法':method,'影像ID':key,'类型':'无对应原图','说明':str(preds[key])})
            for i,key in enumerate(ids,1):
                record={'方法':method,'影像ID':key,'状态':'失败','错误说明':''}
                checkpoint_levels=[]
                try:
                    if key not in preds:raise FileNotFoundError('缺少同编号方法输出')
                    with rasterio.open(refs[key]) as ref,rasterio.open(preds[key]) as pred:
                        audit,effective,spacing=inspect_pair(ref,pred,method,key,overrides.get(method),args.allow_reprojection)
                        audits.append(audit)
                        if args.audit_only:
                            print(f'AUDIT {method} {i}/{len(ids)} {key}: {audit["状态"]}',flush=True)
                            continue
                        if effective!=ref.crs and not args.allow_reprojection:
                            raise ValueError('输出声明/采用CRS与原图不同；请先核查，禁止自动假定为正确投影或自动改标签')
                        with tempfile.TemporaryDirectory(prefix='pair_',dir=scratch) as temp:
                            stats,levels,matrix=evaluate_open_pair(ref,pred,effective,spacing,Path(temp),args.allow_reprojection,args.skip_assd)
                        record.update(stats);record['状态']='成功'
                        record['CRS覆盖说明']=('按用户设置采用 '+overrides[method]+'；未改写TIFF' if method in overrides else '未覆盖')
                        details.extend({'方法':method,'影像ID':key,**row} for row in levels)
                        checkpoint_levels=[{'方法':method,'影像ID':key,**row} for row in levels]
                        totals[method]+=matrix
                except Exception as exc:
                    record['错误说明']=f'{type(exc).__name__}: {exc}'
                    issues.append({'方法':method,'影像ID':key,'类型':'评价失败','说明':record['错误说明']})
                if not args.audit_only:
                    records.append(record)
                    # 每张追加检查点，避免每次重写不断增大的全量表。
                    with (out/'checkpoints.jsonl').open('a',encoding='utf8') as checkpoint:
                        checkpoint.write(json.dumps({'record':record,'levels':checkpoint_levels},ensure_ascii=False,allow_nan=False)+'\n')
                    print(f'{method} {i}/{len(ids)} {key}: {record["状态"]}  elapsed={time.time()-start:.1f}s',flush=True)
            write_csv(out/'空间与配对核查.csv',audits)
            write_csv(out/'问题记录.csv',issues)
            write_csv(out/'逐影像指标.csv',records)
            write_csv(out/'逐等级指标.csv',details)
            if records:
                sums=summarise(records,names,len(ids))
                conf=[{'方法':n,'原图等级':a,'输出等级':b,'像元数':int(totals[n][a,b])} for n in names for a in LEVELS for b in range(7)]
                export_workbook(workbook_path,records,details,audits,issues,sums,conf,run_info)
    finally:
        write_csv(out/'空间与配对核查.csv',audits);write_csv(out/'问题记录.csv',issues)
        write_csv(out/'逐影像指标.csv',records);write_csv(out/'逐等级指标.csv',details)
        run_info.update({'结束时间':datetime.now().isoformat(),'耗时秒':time.time()-start,'预期影像方法对数':len(names)*len(ids),
                         '成功数':sum(r['状态']=='成功' for r in records),'失败数':sum(r['状态']=='失败' for r in records),'问题记录数':len(issues)})
        (out/'run_result.json').write_text(json.dumps(run_info,ensure_ascii=False,indent=2),encoding='utf8')
        if scratch.exists() and not any(scratch.iterdir()):scratch.rmdir()
    if not args.audit_only and records:print(f'Excel结果: {workbook_path}',flush=True)
    print(f'明细输出目录: {out}',flush=True)
    if args.audit_only:
        blocked=sum(x['状态']=='需显式允许跨CRS重投影' for x in audits)
        print(f'仅审计，不生成质量结论。跨CRS待核查 {blocked} 对。')
        return 2 if issues or blocked else 0
    return 2 if issues else 0


if __name__=='__main__':
    raise SystemExit(main())

''')
complexity = _load_embedded("standalone_complexity", r'''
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
# Import-safe copy: logging is managed by adaptive_baselines.py.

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
    raw_arr = np.asarray(band.ReadAsArray(), dtype=np.float64)
    # Mask before integer conversion: NaN/Inf and large NoData sentinels
    # must never enter classification values or GLCM ranges.
    nodata_mask = ~np.isfinite(raw_arr) | (raw_arr == 0)
    nodata_mask |= (band.GetMaskBand().ReadAsArray() == 0)
    if nodata_value_gdal is not None and np.isfinite(nodata_value_gdal):
        nodata_mask |= (raw_arr == nodata_value_gdal)
    values = raw_arr[~nodata_mask]
    if np.any(~np.isin(values, (1, 2, 3, 4, 5, 6))):
        raise ValueError(f"Invalid classification values (expected 1..6): {np.unique(values)[:12]}")
    img_arr = np.full(raw_arr.shape, NODATA_VALUE, dtype=np.int32)
    img_arr[~nodata_mask] = values.astype(np.int32)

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
        actual_min = int(np.min(valid_data))
        actual_max = int(np.max(valid_data))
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
            idx1 = int(val1) - actual_min
            idx2 = int(val2) - actual_min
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



''')

COMPLEXITY = ('SHE', 'GMV', 'CON', 'PD', 'PN', 'TED')



def dump(path, value):
    def encode(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=encode), encoding='utf-8')


def append_checkpoint(path, value):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, default=lambda x: x.item()) + '\n')


def complexity_metrics(path, log_path):
    # 原复杂度代码的PD/TED使用米制分辨率，不自动把角度或英尺当作米。
    with rasterio.open(path) as ds:
        quality.geometry(ds, '方法输出')
        if not ds.crs.is_projected or not math.isclose(ds.crs.linear_units_factor[1], 1., rel_tol=1e-9):
            raise ValueError('复杂度PD/TED要求方法输出为米制投影坐标系')
    with log_path.open('a', encoding='utf-8') as log, redirect_stdout(log):
        features = complexity.calculate_all_complexity(str(path))
    if features is None or len(features) != 6:
        raise RuntimeError('复杂度计算失败，详见metrics_debug.log')
    return dict(zip(COMPLEXITY, features))


CHANGE_METRICS = ('VPN', 'VPD')
AUDIT_COLUMNS = ('原图PN', '原图PD', '原图有效面积_km2', '输出原生有效面积_km2',
                 '评价面积_km2', '原图有效像元数', '输出覆盖率', 'PD单位', '比较状态', *CHANGE_METRICS)


def comparable_patch_metrics(ref_path, pred_path, method, image_id, override, allow, work):
    # 使用完整原图有效域，缺失则拒绝比较，不以缩小分母掩盖数据丢失。
    with rasterio.open(ref_path) as ref, rasterio.open(pred_path) as pred:
        audit, effective, spacing = quality.inspect_pair(ref, pred, method, image_id, override, allow)
        with tempfile.TemporaryDirectory(prefix='patch_', dir=work) as temp:
            r = g = None
            try:
                r, g, hist, available = quality.prepare_arrays(ref, pred, effective, Path(temp), allow)
                valid = r > 0
                n = int(valid.sum())
                if not n:
                    raise ValueError('原图有效区域为空')
                covered = int(((g > 0) & valid).sum())
                area = n * spacing[0] * spacing[1] / 1e6
                result = {'原图有效面积_km2': area, '评价面积_km2': area,
                          '原图有效像元数': n, '输出覆盖率': covered / n,
                          'PD单位': '个/km²（投影平面面积）',
                          '比较状态': '不可比：输出未完整覆盖原图有效域'}
                if effective.is_projected:
                    factor = float(effective.linear_units_factor[1])
                    result['输出原生有效面积_km2'] = int(hist[1:].sum()) * abs(pred.transform.a * pred.transform.e) * factor**2 / 1e6
                if covered != n:
                    return result
                a = np.where(valid, r, complexity.NODATA_VALUE).astype(np.int32)
                b = np.where(valid, g, complexity.NODATA_VALUE).astype(np.int32)
                pd0, pn0 = complexity.patch_density(a, valid_pixels=n, pixel_width=spacing[1], pixel_height=spacing[0])
                pd1, pn1 = complexity.patch_density(b, valid_pixels=n, pixel_width=spacing[1], pixel_height=spacing[0])
                result.update({'原图PN': pn0, '原图PD': pd0, 'PN': pn1, 'PD': pd1,
                               'VPN': 1 - pn1 / pn0 if pn0 else None,
                               'VPD': 1 - pd1 / pd0 if pd0 else None, '比较状态': '成功'})
                return result
            finally:
                for arr in (r, g):
                    if isinstance(arr, np.memmap) and not arr._mmap.closed:
                        arr._mmap.close()


def metric_summary(records, methods=None):
    rows = []
    methods = methods or list(dict.fromkeys(r['方法'] for r in records))
    keys = (*COMPLEXITY, *quality.METRICS, *CHANGE_METRICS)
    for metric in keys:
        id_sets = [{r['影像ID'] for r in records if r['方法'] == m and quality._number(r.get(metric))} for m in methods]
        common = set.intersection(*id_sets) if id_sets else set()
        for scope in ('各方法有效样本', '所有方法共同有效样本'):
            for method in methods:
                vals = [float(r[metric]) for r in records if r['方法'] == method
                        and quality._number(r.get(metric))
                        and (scope == '各方法有效样本' or r['影像ID'] in common)]
                q = np.percentile(vals, [25, 50, 75]) if vals else [None]*3
                rows.append({'方法': method, '指标': metric, '样本口径': scope,
                             '均值': math.fsum(vals)/len(vals) if vals else None,
                             '中位数': q[1], 'Q1': q[0], 'Q3': q[2],
                             'IQR': q[2]-q[0] if vals else None, '有效影像数': len(vals)})
    return rows


def export_two_sheets(path, records, methods):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    first = wb.active
    first.title = 'Sheet1'
    second = wb.create_sheet('Sheet2')
    columns = ['方法', '影像ID', '文件名', *COMPLEXITY, *quality.METRICS,
               *AUDIT_COLUMNS, '状态', '复杂度状态', '质量状态', '错误说明', '文件路径']
    first.append(columns)
    for record in records:
        first.append([record.get(key) for key in columns])
    summary = metric_summary(records, methods)
    second.append(['方法', '指标', '样本口径', '均值', '中位数', 'Q1', 'Q3', 'IQR', '有效影像数'])
    for record in summary:
        second.append([v.item() if isinstance(v, np.generic) else v for v in record.values()])
    for ws in (first, second):
        ws.freeze_panes = 'C2' if ws == first else 'B2'
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        for cell in ws[1]:
            cell.font = Font(name='微软雅黑', bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='24476A')
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        ws.row_dimensions[1].height = 36
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = Font(name='微软雅黑', size=10)
                if isinstance(cell.value, (float, np.floating)):
                    cell.number_format = '0.000000'
                elif isinstance(cell.value, (int, np.integer)):
                    cell.number_format = '0'
    from openpyxl.utils import get_column_letter
    for index, key in enumerate(columns, 1):
        first.column_dimensions[get_column_letter(index)].width = (
            28 if key == '方法' else 55 if key in ('文件路径', '错误说明') else
            32 if key == '文件名' else 25 if len(key) > 12 else 16)
    for key, width in {'A': 30, 'B': 36, 'C': 20, 'D': 18}.items():
        second.column_dimensions[key].width = width
    # 原子替换，避免写到一半留下损坏的工作簿。
    temporary = path.with_name(path.stem + '.writing.xlsx')
    wb.save(temporary)
    temporary.replace(path)
    return summary


def resolve_methods(args, parser):
    if args.methods:
        if args.names:
            parser.error('--names仅与--root配合使用')
        paths = [p.resolve() for p in args.methods]
    else:
        root = args.root.resolve()
        if not root.is_dir():
            parser.error(f'输入目录不存在: {root}')
        paths = [root / name for name in args.names] if args.names else [
            p for p in sorted(root.iterdir()) if p.is_dir() and
            any(f.is_file() and f.suffix.lower() in ('.tif', '.tiff') for f in p.rglob('*'))]
        if any(p.is_file() and p.suffix.lower() in ('.tif', '.tiff') for p in root.iterdir()):
            if not args.names:
                paths.insert(0, root)
    if not paths or any(not p.is_dir() for p in paths):
        parser.error('未找到方法结果目录，或指定的方法目录不存在')
    if len({p.name for p in paths}) != len(paths) or len(set(paths)) != len(paths):
        parser.error('方法目录名重复或目录重复，无法可靠分组')
    return {p.name: p for p in paths}


def main(argv=None):
    import re
    from tqdm import tqdm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path(REFERENCE_DIR))
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--root', type=Path, default=Path(METHOD_ROOT))
    group.add_argument('--methods', nargs='+', type=Path, default=[Path(p) for p in METHOD_DIRS] if METHOD_DIRS else None)
    parser.add_argument('--names', nargs='+', default=METHOD_NAMES)
    parser.add_argument('--output', type=Path, default=Path(OUTPUT_DIR), help='输出根目录，默认E盘根目录')
    parser.add_argument('--ids', nargs='+', default=IMAGE_IDS, help='可选：仅计算指定四位编号')
    parser.add_argument('--limit-per-method', type=int, default=MAX_FILES_PER_METHOD,
                        help='每个方法按文件名排序后最多计算多少张；默认100，0表示不限')
    parser.add_argument('--prediction-crs', action='append', default=PREDICTION_CRS, metavar='METHOD=EPSG:CODE')
    parser.add_argument('--no-default-crs-override', action='store_true', default=not USE_DEFAULT_CRS_OVERRIDE)
    parser.add_argument('--allow-reprojection', action='store_true', default=ALLOW_REPROJECTION)
    args = parser.parse_args(argv)
    if args.limit_per_method < 0:
        parser.error('--limit-per-method必须大于等于0')
    methods = resolve_methods(args, parser)
    refs = quality.index_tiffs(args.reference)
    ids = {str(value).zfill(4) for value in args.ids} if args.ids else None
    overrides = {} if args.no_default_crs_override else {
        name: 'EPSG:3395' for name in methods if name.lower() in ('m9_progressive', 'mor', 'res', 'slic')}
    explicit = set()
    for setting in args.prediction_crs:
        name, separator, crs = setting.partition('=')
        if not separator or name not in methods or name in explicit:
            parser.error('--prediction-crs应为方法目录名=EPSG:CODE，且不可重复')
        rasterio.crs.CRS.from_user_input(crs)
        overrides[name] = crs
        explicit.add(name)
    tasks, seen, selection = [], set(), {}
    for method, folder in methods.items():
        candidates = []
        for path in sorted(folder.rglob('*'),
                           key=lambda p: (p.name.casefold(), str(p.relative_to(folder)).casefold())):
            if not path.is_file() or path.suffix.lower() not in ('.tif', '.tiff'):
                continue
            # root自身的TIFF与方法子目录分别归组，防止重复计算。
            if folder == args.root.resolve() and path.parent != folder:
                continue
            if path.resolve() in seen:
                continue
            match = re.match(r'^(\d{4})(?!\d)', path.stem)
            image_id = match.group(1) if match else ''
            if ids is not None and image_id not in ids:
                continue
            seen.add(path.resolve())
            candidates.append((method, path, image_id))
        chosen = candidates[:args.limit_per_method] if args.limit_per_method else candidates
        tasks.extend(chosen)
        selection[method] = {'符合条件TIFF数': len(candidates), '本次选择数': len(chosen),
                             '选择文件': [str(path) for _, path, _ in chosen]}
    if not tasks:
        parser.error('没有符合条件的TIFF')
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    excel = output_root / f'栅格综合指标_{stamp}.xlsx'
    work = output_root / f'栅格综合指标明细_{stamp}'
    work.mkdir()
    dump(work / 'run_config.json', {
        'reference': args.reference, 'methods': methods, 'input_tiffs': len(tasks),
        'metrics': [*COMPLEXITY, *quality.METRICS], 'crs_overrides': overrides,
        '每方法数量限制': args.limit_per_method,
        '选择顺序': '先筛选TIFF和可选ids，再按文件名排序，截取每个方法的前N张；不随机抽样',
        '各方法选择清单': selection,
        'aggregation': '每种方法每项指标对有限有效的逐图值等权求均值；失败/未定义不填0',
        'scope': '只遍历实际存在的TIFF，不为缺少的编号生成空记录；不导出逐等级结果',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    records = []
    started = time.perf_counter()
    print(f'TIFF数量: {len(tasks)}；方法数: {len(methods)}', flush=True)
    for method, info in selection.items():
        print(f'{method}: 符合条件 {info["符合条件TIFF数"]} 张，本次计算 {info["本次选择数"]} 张', flush=True)
    print(f'Excel: {excel}', flush=True)
    print('PD/PN按原图格网和完整有效域比较；VPN/VPD保留符号；其余指标沿用原口径。', flush=True)
    try:
        with tqdm(tasks, desc='计算指标', unit='张', dynamic_ncols=True) as bar:
            for method, path, image_id in bar:
                bar.set_postfix_str(f'{method}/{path.name}', refresh=True)
                row = {'方法': method, '影像ID': image_id, '文件名': path.name,
                       '文件路径': str(path), '复杂度状态': '失败', '质量状态': '失败'}
                errors = []
                try:
                    row.update(complexity_metrics(path, work / 'metrics_debug.log'))
                    row['复杂度状态'] = '成功'
                except Exception as exc:
                    errors.append(f'复杂度: {type(exc).__name__}: {exc}')
                try:
                    if not image_id or image_id not in refs:
                        raise FileNotFoundError(f'没有对应原图：编号={image_id!r}')
                    with rasterio.open(refs[image_id]) as ref, rasterio.open(path) as pred:
                        audit, effective, spacing = quality.inspect_pair(
                            ref, pred, method, image_id, overrides.get(method), args.allow_reprojection)
                        with tempfile.TemporaryDirectory(prefix='quality_', dir=work) as temporary:
                            stats, levels, matrix = quality.evaluate_open_pair(
                                ref, pred, effective, spacing, Path(temporary), args.allow_reprojection, False)
                    # 逐等级结果只供内部计算整图指标，绝不导出。
                    row.update({key: stats[key] for key in quality.METRICS})
                    row['质量状态'] = '成功'
                    del stats, levels, matrix, audit
                except Exception as exc:
                    errors.append(f'质量: {type(exc).__name__}: {exc}')
                # PD/PN仅采用统一域结果；失败时不回退到原生栅格值。
                row.pop('PD', None)
                row.pop('PN', None)
                try:
                    if image_id not in refs:
                        raise ValueError('缺少对应原图')
                    row.update(comparable_patch_metrics(refs[image_id], path, method, image_id,
                               overrides.get(method), args.allow_reprojection, work))
                    if row['比较状态'] != '成功':
                        raise ValueError(row['比较状态'])
                except Exception as exc:
                    row['复杂度状态'] = '失败'
                    row.setdefault('比较状态', '失败')
                    errors.append(f'PD/PN比较: {exc}')
                successes = sum(row[key] == '成功' for key in ('复杂度状态', '质量状态'))
                row['状态'] = ('失败', '部分成功', '成功')[successes]
                row['错误说明'] = '; '.join(errors)
                records.append(row)
                append_checkpoint(work / 'checkpoints.jsonl', row)
                gc.collect()
    except KeyboardInterrupt:
        print('\n已中断，正在保存已完成影像的结果。', flush=True)
    finally:
        if records:
            summary = export_two_sheets(excel, records, list(methods))
            quality.write_csv(work / 'per_image.csv', records)
            quality.write_csv(work / 'method_means.csv', summary)
            result = {'计划影像数': len(tasks), '完成影像数': len(records),
                      '全部指标成功数': sum(r['状态'] == '成功' for r in records),
                      '部分成功数': sum(r['状态'] == '部分成功' for r in records),
                      '失败数': sum(r['状态'] == '失败' for r in records),
                      'Excel': str(excel), '总耗时(s)': time.perf_counter() - started}
            dump(work / 'run_result.json', result)
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if len(records) == len(tasks) and all(r['状态'] == '成功' for r in records) else 2



# ================= 失败记录补算参数 =================
PREVIOUS_RUN = Path(r'E:\栅格综合指标明细_20261103_224511_731656')
REPAIR_OUTPUT = Path(OUTPUT_DIR) / '失败补算结果'
# 用户已确认：本次两个形态学方法中的255作为无效值。
# 示例：{'05_自适应开闭运算', '06_自适应闭运算'}
CONFIRMED_255_NODATA_METHODS = {'05_自适应开闭运算', '06_自适应闭运算'}
# ===================================================


def clean_copy(source, destination, allow_255=False):
    """只写临时副本：合并显式NoData、掩膜、非有限值；不重分类。"""
    counts = {'显式NoData像元': 0, '有效类别像元': 0, '确认255像元': 0}
    with rasterio.open(source) as ds:
        if ds.count != 1:
            raise ValueError('要求单波段分类栅格')
        profile = ds.profile.copy()
        profile.update(driver='GTiff', dtype='uint8', nodata=0, count=1,
                       compress='lzw', BIGTIFF='IF_SAFER')
        profile.pop('predictor', None)
        with rasterio.open(destination, 'w', **profile) as out:
            for _, win in ds.block_windows(1):
                raw = ds.read(1, window=win)
                valid = (ds.read_masks(1, window=win) > 0) & np.isfinite(raw)
                if ds.nodata is not None and np.isfinite(ds.nodata):
                    explicit = raw == ds.nodata
                    counts['显式NoData像元'] += int(explicit.sum())
                    valid &= ~explicit
                if allow_255:
                    counts['确认255像元'] += int((valid & (raw == 255)).sum())
                    valid &= raw != 255
                bad = valid & ~np.isin(raw, (0, 1, 2, 3, 4, 5, 6))
                if bad.any():
                    raise ValueError(f'{source}: 未声明或未确认的类别 {np.unique(raw[bad])[:12].tolist()}；不自动改为背景')
                values = np.zeros(raw.shape, dtype=np.uint8)
                values[valid] = raw[valid].astype(np.uint8)
                counts['有效类别像元'] += int((values > 0).sum())
                out.write(values, 1, window=win)
    return counts


def repair_main():
    parser = argparse.ArgumentParser(description='直接运行补算旧运行中失败的记录；--audit-only只核查')
    parser.add_argument('--previous', type=Path, default=PREVIOUS_RUN)
    parser.add_argument('--output', type=Path, default=REPAIR_OUTPUT)
    parser.add_argument('--run', action='store_true', default=True, help='执行补算（默认开启，兼容旧命令）')
    parser.add_argument('--audit-only', action='store_true', help='仅核查，不执行补算')
    parser.add_argument('--limit', type=int, default=0, help='调试时限制补算条数，0不限')
    args = parser.parse_args()
    previous = args.previous.resolve()
    config = json.loads((previous/'run_config.json').read_text(encoding='utf-8'))
    records = [json.loads(line) for line in (previous/'checkpoints.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    keys = [(r['方法'], r['影像ID']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('旧记录存在重复方法/影像ID，请先核查')
    targets = [r for r in records if r['状态'] == '失败']
    if args.limit:
        targets = targets[:args.limit]
    print(f'已有记录 {len(records)}；本次目标 {len(targets)}；其余记录保留。', flush=True)
    if args.audit_only:
        from collections import Counter
        print('失败原因:', dict(Counter('未声明255' if '[255]' in r.get('错误说明','') else '已声明NoData待修复' for r in targets)), flush=True)
        print('当前仅核查；直接运行即可补算。两个形态学方法中的255作为无效值。')
        return 0
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    work = args.output.resolve()/f'补算_{stamp}'
    work.mkdir(parents=True)
    refs = quality.index_tiffs(Path(REFERENCE_DIR))
    overrides = config.get('crs_overrides', {})
    # 旧配置未记录此选项时沿用该脚本头部设置；本次数据均为同CRS。
    allow = ALLOW_REPROJECTION
    updates = {}
    audits = []
    dump(work/'repair_config.json', {'previous': previous, '目标数':len(targets),
         '原图目录': REFERENCE_DIR, '确认255方法': sorted(CONFIRMED_255_NODATA_METHODS), 'allow_reprojection':allow,
         '说明':'只修复读取和NoData解释，不改原TIFF；成功/部分成功旧记录不重算',
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    try:
        for index, old in enumerate(targets, 1):
            method, image_id = old['方法'], old['影像ID']
            key = (method, image_id)
            row = dict(old)
            audit_row = {'方法':method, '影像ID':image_id, '原状态':old['状态']}
            print(f'[{index}/{len(targets)}] {method}/{image_id}', flush=True)
            try:
                with tempfile.TemporaryDirectory(prefix='clean_', dir=work) as temporary:
                    temp = Path(temporary)
                    pred_copy, ref_copy = temp/'prediction.tif', temp/'reference.tif'
                    audit_row['输出清理'] = clean_copy(Path(old['文件路径']), pred_copy,
                        method in CONFIRMED_255_NODATA_METHODS)
                    audit_row['原图清理'] = clean_copy(refs[image_id], ref_copy)
                    # 原生复杂度重新计算，避免保留曾受异常类别污染的旧值。
                    for metric in (*COMPLEXITY, *quality.METRICS, *AUDIT_COLUMNS):
                        row.pop(metric, None)
                    errors = []
                    row['复杂度状态'] = row['质量状态'] = '失败'
                    native_ok = False
                    try:
                        row.update(complexity_metrics(pred_copy, work/'metrics_debug.log'))
                        native_ok = True
                    except Exception as exc:
                        errors.append(f'复杂度: {type(exc).__name__}: {exc}')
                    try:
                        with rasterio.open(ref_copy) as ref, rasterio.open(pred_copy) as pred:
                            _, effective, spacing = quality.inspect_pair(ref, pred, method, image_id, overrides.get(method), allow)
                            stats, _, _ = quality.evaluate_open_pair(ref, pred, effective, spacing, temp, allow, False)
                        row.update({k: stats[k] for k in quality.METRICS})
                        row['质量状态'] = '成功'
                    except Exception as exc:
                        errors.append(f'质量: {type(exc).__name__}: {exc}')
                    row.pop('PD', None); row.pop('PN', None)
                    try:
                        row.update(comparable_patch_metrics(ref_copy, pred_copy, method, image_id, overrides.get(method), allow, work))
                        if row['比较状态'] != '成功':
                            raise ValueError(row['比较状态'])
                        if native_ok:
                            row['复杂度状态'] = '成功'
                    except Exception as exc:
                        row.setdefault('比较状态', '失败')
                        errors.append(f'PD/PN比较: {exc}')
                    successes = sum(row[k] == '成功' for k in ('复杂度状态','质量状态'))
                    row['状态'] = ('失败','部分成功','成功')[successes]
                    row['错误说明'] = '; '.join(errors)
                    audit_row['补算结果'] = row['状态']
            except Exception as exc:
                # 无法确认的255等情况：保留旧记录，不伪造修复结果。
                audit_row['补算结果'] = '保留旧记录：待核查'
                audit_row['原因'] = f'{type(exc).__name__}: {exc}'
            updates[key] = row
            audits.append(audit_row)
            append_checkpoint(work/'repair_checkpoints.jsonl', {'record':row,'audit':audit_row})
            gc.collect()
    except KeyboardInterrupt:
        print('已中断，保存已经补算的结果。', flush=True)
    finally:
        merged = [updates.get((r['方法'],r['影像ID']),r) for r in records]
        excel = work/'栅格综合指标_合并补算.xlsx'
        summary = export_two_sheets(excel, merged, list(config['methods']))
        quality.write_csv(work/'per_image.csv', merged)
        quality.write_csv(work/'method_means.csv', summary)
        for row in merged:
            append_checkpoint(work/'checkpoints.jsonl',row)
        config['reference'] = REFERENCE_DIR
        dump(work/'run_config.json',config)
        dump(work/'repair_audit.json',audits)
        result = {'原记录数':len(records),'已处理目标数':len(updates),
                  '全部指标成功数':sum(r['状态']=='成功' for r in merged),
                  '部分成功数':sum(r['状态']=='部分成功' for r in merged),
                  '失败数':sum(r['状态']=='失败' for r in merged),'Excel':str(excel)}
        dump(work/'run_result.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return 0


if __name__ == '__main__':
    from osgeo import gdal
    gdal.UseExceptions()
    raise SystemExit(repair_main())
