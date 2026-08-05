# Stage-1 报告：几何大模型（Pi3/Pi3X）在鱼眼视频上的位姿与几何预测

日期：2026-08-03 ~ 2026-08-05 · 硬件：RTX 4090 48GB · 环境：conda `pi3x`（推理）/ `habitat`（渲染）

研究背景：目标是 fisheye-direct 3DGS（不 undistort 直接用鱼眼建图）。Stage-1 验证用 Pi3 类
feed-forward 几何模型从鱼眼视频估计相机位姿与稠密几何的可行性/必要性，并确定最优输入方案。

## 1. 数据

Replica room0 网格 + NICE-SLAM 轨迹（2000 帧 4×4 cam→world OpenCV），habitat-sim 渲染
Double-Sphere 鱼眼 RGB-D（深度 = 欧氏 ray distance）+ 逐像素单位光线 `rays_cv.npy`：

| 数据集 | DS 参数 (512px) | HFOV / 对角 FOV |
|---|---|---|
| `data/replica_fisheye/room0`（另有 room1/2、office0） | fx=190.4, ξ=-0.209, α=0.594 | 123.0° / 178.0° |
| `data/replica_fisheye/room0_wide200` | fx=160, ξ=0.30, α=0.57 | **201°** / 角落达 128°（z<0，>180° regime，单针孔 undistort 物理不可行） |

加载约定：512→504 中心裁剪（零缩放，保持 rays 逐像素对齐；默认 loader 会因 PIXEL_LIMIT 缩放）。

## 2. 方法（表格中的 exp 名）

| exp | 输入 | 模型 |
|---|---|---|
| `pi3_raw` / `pi3x_norays` | 原始鱼眼 504² | Pi3 / Pi3X(无条件) |
| `pi3_undist` / `pi3x_undist` | DS→90°HFOV 针孔 remap（对角 109.5°，200° 镜头下仅保留 ~1/4 立体角） | Pi3 / Pi3X |
| `pi3x_undist_rays` | undistort + 匹配针孔 intrinsics 条件 | Pi3X |
| `pi3x_rays` / `pi3x_rays_clamp` | 鱼眼 + DS ray 条件（原样 / 边角 clamp 75°） | Pi3X |
| `pi3_rig` / `pi3x_rig` / `pi3x_rig_intr` | **多针孔 rig**：每帧→中心+4 环视图（tilt 60°、各 100°HFOV、336px），共享光心、已知纯旋转外参 E_v；预测后按 `T(i,v)·E_v⁻¹` SVD 旋转平均聚合 | Pi3 / Pi3X / Pi3X+intrinsics |

评估：Sim(3)/Umeyama 对齐后 ATE-RMSE、RPE；全 pair RRA@τ/RTA@τ。Mapping：全局中位数尺度对齐
AbsRel、δ<1.25；融合点云（rig 用 ownership-mask 球面 Voronoi dedup）accuracy/completeness@τ +
**单帧 completeness**。全部 83 行位姿指标见 `outputs/fisheye_eval/ALL_POSE_METRICS.csv`。

## 3. 核心结果

### R1 · 输入方案对比（123° 镜头, room0, 100 帧 stride 10）

| 方案 | ATE(m) | RRA@5 | RTA@5 |
|---|---|---|---|
| undistort→Pi3X(+intr) | **0.008** | 1.00 | 1.00 |
| undistort→Pi3 | 0.011 | 1.00 | 1.00 |
| raw→Pi3X / raw→Pi3 | 0.256 / 0.248 | 0.72 / 0.48 | 0.17 / 0.14 |
| 鱼眼+ray 条件→Pi3X（clamp 也无效） | 0.572 (0.487) | 0.40 | 0.04 |

**发现 1**：raw 鱼眼 zero-shot 退化 ~25×。**发现 2**：鱼眼 ray 条件**有害**——DS ray-xy 场（径向 tan
尺度、边角 |xy|≈17）对只见过针孔线性 ray 场的 `ray_embed` 整体 OOD；对照组 undistort+针孔 intrinsics
条件微幅**有益**（0.0082→0.0078），证明机制没坏、坏在分布。

### R2 · 压力测试：undistort 在 123° 打不崩

stride 25→400（帧均旋转 9°→80°，N=40→5）+ 急转弯段 + 对抗帧集（3 帧两两旋转 ≥91°/≥121.6°，
90° 视锥方向零重叠）：undistort ATE 始终 0.008–0.018、RRA/RTA@5=100%。原因：小房间内不同朝向仍看到
相同表面（surface 共视≠方向重叠），Pi3 靠场景级联合推理闭合。**负结果，划定了论证边界。**

### R3 · 200° 镜头：undistort 出现裂缝，rig 全面胜出

| wide200 配置 | pi3x_rig | pi3x_rig_intr | pi3_undist | pi3_raw |
|---|---|---|---|---|
| s25 N=40 | 0.011 / 100% | **0.009 / 100%** | 0.014 / 100% | 0.308 / 10% |
| s400 N=5 | **0.010 / 100%** | 0.013 / 100% | 0.070 / **60%** | 0.430 / 0% |
| 对抗 ≥121.6° N=3 | 0.005 / 100% | **0.003 / 100%** | 0.030 / 100% | 0.151 / 0% |

（ATE / RTA@5。）rig 尽管每视图分辨率更低仍全配置最优；压力配置下比 undistort 好 7–12×。
**rig 内部一致性**（预测 view 间旋转 vs E_v，正常 0.5–0.8°）是免费的无 GT 质量信号——唯一一次退化
（pi3_rig s400，RRA@5 60%）对应一致性 7.1°。Pi3X 骨干比 Pi3 更稳。

### R4 · Mapping 定量（wide200 s25；τ=5cm）

| 方案 | AbsRel | acc<5cm | clip comp | **单帧 comp** |
|---|---|---|---|---|
| pi3_rig | 0.017（中心 0.010/环 0.018） | 96.7% | 99.4% | **74.7%** |
| pi3x_rig | 0.015 | 95.2% | 98.9% | **72.6%** |
| pi3_undist | 0.010 | 98.0% | 98.2% | 31.6% |
| pi3_raw | —（几何崩坏） | 0.1% | 0.9% | 0.1% |

**发现 3**：单帧场景覆盖 rig = undistort 的 **2.3×**（遮挡上限 ~80%，rig 已贴近）；clip 级
completeness 在旋转轨迹上无区分度（必须报 per-frame）。**发现 4**：raw 鱼眼几何比位姿更糟
（acc 中位 0.66m）——针孔 unprojection 在畸变下彻底失效，比 pose 表更强的 motivation。
**发现 5**：rig 深度无覆盖代价（中心=undistort 水平，环视图仅 +0.6–0.8pp AbsRel）。

## 4. Stage-1 结论

1. **多针孔 rig 是推荐方案**：pose 全配置最优 + 全 FOV 几何 + 零训练 + 自带质量信号；
   `pi3x_rig_intr`（Pi3X + 每视图针孔 intrinsics 条件）综合最佳。
2. **必要性论证要靠宽 FOV + mapping**：pose 单独论证不动 undistort（R2 负结果），但 >180° 下
   undistort 有 60% RTA 裂缝 + 2.3× 单帧覆盖差距 + 物理不可行性（单针孔盖不住 >180°）。
3. **鱼眼直喂现有模型（含 ray 条件）不可行**，需要微调或 rig 式分解——这是方法创新的空间。

## 5. 产物清单

| 路径 | 内容 |
|---|---|
| `tools/fisheye_pose_experiments.py` | 10 种 exp 模式；`--frames` 任意帧集；rig 生成/聚合/一致性 |
| `tools/fisheye_mapping_eval.py` | mapping 评估：ownership dedup、ray-distance remap GT、per-frame comp |
| `tools/pose_metrics.py` | Sim(3) 对齐 + ATE/RPE/RRA/RTA（含自检） |
| `tools/render_replica_fisheye.py` / `_batch.sh` | habitat DS 鱼眼渲染（任意 DS 参数/帧范围） |
| `outputs/fisheye_eval/ALL_POSE_METRICS.csv` | 全部 83 行位姿指标汇总 |
| `outputs/fisheye_eval/<config>/metrics.json` + `poses_*.npz` | 每配置指标与预测位姿（22 个配置） |
| `outputs/fisheye_eval/wide200_s25_mapping/` | mapping 指标 + 四方法点云 ply + GT ply |
| `outputs/fisheye_eval/wide200_s25_rig/rig_sample0_v*.jpg` | rig 视图样例 |
| `docs/fisheye_research_todo.md` | 后续待办（②rig-aware 聚合、③泛化复现） |
| `pi3/models/pi3x.py` 本地修复 | 无 pose 条件时跳过 16GB 无用 attention mask（数值不变） |

## 6. 复现命令

```bash
PY=/home/asus/miniconda3/envs/pi3x/bin/python
# 位姿（任选 exp/配置）
$PY tools/fisheye_pose_experiments.py --exp pi3x_rig pi3_undist pi3_raw \
    --scene_dir data/replica_fisheye/room0_wide200 --stride 25 --out_dir outputs/fisheye_eval/wide200_s25_rig
# mapping
$PY tools/fisheye_mapping_eval.py --scene_dir data/replica_fisheye/room0_wide200 \
    --exp pi3x_rig pi3_undist pi3_raw --stride 25 --out_dir outputs/fisheye_eval/wide200_s25_mapping --save_ply
# 渲染新场景/新 FOV（habitat env）
/home/asus/miniconda3/envs/habitat/bin/python tools/render_replica_fisheye.py \
    --scene_dir data/replica_v1/room_0 --traj data/Replica/room0/traj.txt \
    --out data/replica_fisheye/room0_wide200 --fx 160 --fy 160 --xi 0.30 --alpha 0.57
```
