# Fisheye × Pi3/Pi3X — 待办实验（stage-1 后续）

背景：多针孔 rig（每帧鱼眼 → 中心 + 4 个 tilt 60° 视图，各 100° HFOV @336px，共享光心、已知纯旋转外参 E_v）在 wide200（201° 鱼眼）上全面胜出：pose 上所有配置最优（压力配置下比单针孔 undistort 好 7–12 倍 ATE），且覆盖全视场。已有结果见 `outputs/fisheye_eval/`（16+ 配置），实验入口 `tools/fisheye_pose_experiments.py`，指标库 `tools/pose_metrics.py`。

以下按价值排序。

## ① Mapping 侧定量评估 — ✅ 已完成 (2026-08-05)

实现：`tools/fisheye_mapping_eval.py`（ownership-mask dedup + ray-distance remap GT + per-frame completeness）。
wide200 s25 结果（acc<5cm / clip comp<5cm / **单帧 comp<5cm** / AbsRel）：
- pi3_rig: 96.7% / 99.4% / **74.7%** / 0.017（中心视图 0.010，环视图 0.018）
- pi3x_rig: 95.2% / 98.9% / **72.6%** / 0.015
- pi3_undist: 98.0% / 98.2% / **31.6%** / 0.010
- pi3_raw: 0.1% / 0.9% / 0.1% / —（几何完全崩坏，acc 中位数 0.66 m）
结论：clip 级 completeness 在旋转轨迹上区分不出方法（窄视场累积也能盖满房间）；**单帧场景覆盖 rig 是 undistort 的 2.3 倍**（72–75% vs 32%，单点观测的遮挡上限约 80%，rig 已接近）；rig 深度精度整体 AbsRel ~1.5–1.7%，环视图仅比中心（=undistort 水平）差 0.6–0.8 个百分点；raw 鱼眼几何证实不可用。

<details>原方案（保留供参考）</details>


目前只评了 pose。Rig 的核心卖点是「pose + 全 FOV 稠密几何」双收，需要量化几何质量：

- **GT 来源**：渲染数据自带每帧 GT depth（`results/depth*.png`，16-bit，欧氏 ray distance ×6553.5）。关键便利：ray distance 对旋转不变，而 rig 视图与鱼眼**共享光心**，所以每个虚拟针孔视图的 GT depth 可以直接用与 RGB 相同的 remap 表从鱼眼 GT depth 重采样得到（再乘视图内单位光线的 z 分量即得 per-view z-depth）。
- **每视图深度指标**：预测 `local_points[..., 2]` vs GT z-depth，尺度对齐（median 或复用 pose 评估的 Sim(3) scale）后算 AbsRel、δ<1.25；用 `sigmoid(conf)>0.1` + `depth_edge` 掩码。
- **场景级 completeness / accuracy**（rig 相对 undistort 的决定性优势指标）：融合点云 vs GT 点云的双向距离——accuracy（预测点到 GT 的距离）+ completeness（GT 表面被预测覆盖的比例，阈值 τ）。undistort 每帧只覆盖 ~1/4 立体角，completeness 应显著落后；这是论文里「必要性」论证的定量证据。
- **对照组**：pi3_undist（90° 中心）、pi3_raw（原始鱼眼直出点云，几何应因畸变系统性变形）、rig 三变体，同一 clip。

## ② 推理时强制共享光心的 rig-aware 聚合（目前是事后平均）

现状：模型把 N×K 视图当独立相机，共光心约束只在预测后用于聚合（`T_pred(i,v)·E_v⁻¹` 取均值）。预测本身违反约束（同帧视图光心不重合，平移残差达帧间 baseline 的 2–12%；view 间旋转与 E_v 差 0.5–0.8°）。两条零训练路径：

- **路径 A（Pi3X pose 条件注入）**：只对参考帧（frame 0）的 5 个视图打开 `mask_add_pose`，`poses=` 喂已知 E_v（纯旋转零平移）。模型解码时即被告知这 5 台相机的真实相对结构（≥2 帧为 True 满足 API 要求），既定 gauge 又对齐全体预测。检验「结构先验进入推理后预测本身是否变好」。
- **路径 B（point map 直解 rig 位姿，绕过 pose head 平均）**：用固定 E_v 把同帧 5 个视图的 local point map 拼成完整 200° rig 点云（严格满足共光心），然后每帧解一个 6-DoF 刚体变换（置信度加权 Procrustes 对齐到全局），代替「5 个 pose 各自预测再平均」。与 ① 共用拼云基础设施。
- **低成本中间档**：聚合时按 rig 一致性加权/剔除离群视图（s400 的 pi3_rig 失败案例中，一致性 7.1° 明确指认了坏视图，说明可行）。

## ③ 泛化复现：123° 镜头 rig 配置 + 其他场景

- **123° 镜头（`data/replica_fisheye/room0`）**：现 rig 默认 tilt 60°/FOV 100° 是为 200° 镜头设计的，123°（半角 61.5°H / 89°D）需要小 rig，例如 tilt 35°、per-view FOV 70–80°，或 1+4 改 1+8 小视图；验证 rig 优势在窄鱼眼上是否仍成立（那里 undistort 损失小，预期差距缩小——这本身是论文里「FOV 越宽 rig 越必要」的趋势证据）。
- **其他场景**：room1 / room2 / office0 已渲染（123°），复现主要结论排除单场景过拟合；wide200 版本需要用 `tools/render_replica_fisheye.py --fx 160 --xi 0.30 --alpha 0.57` 补渲染。
- 汇总时固定 clip 协议（stride 25 主配置 + s400 少帧 + 对抗帧集）以便跨场景对表。

## 无 GT 质量信号（顺带记录，实用价值高）

rig 内部一致性（预测 view 间相对旋转 vs E_v；同帧光心平移残差/baseline）是免费的预测质量探针：正常 0.5–0.8° / 0.02–0.12，唯一一次 pose 退化对应 7.1°。部署时可用于 per-clip 置信评估、聚合加权、或触发 fallback。

## ④ 自标定可行性 — 敏感度扫描 ✅ 已完成 (2026-08-06)

问题：rig 一致性残差（无 GT）能否作为目标函数反解鱼眼内参。方法：用扰动的 DS 参数生成 rig 视图
（wide200，10 帧），单轴扫 fx±20% / ξ±0.15 / α±0.12，看残差是否在真值附近呈碗形。
脚本 `tools/rig_selfcalib_sensitivity.py`，数据+图 `outputs/fisheye_eval/selfcalib_scan/`。

**结论：三个参数全部呈干净的单峰碗形 → 自标定成立，可以开始黑盒优化。**
- 平移残差（共光心违反度）是更优的目标：三轴最小值都恰好落在 GT（旋转残差的最小值有小偏移：fx +3%、ξ -0.03）。
- 动态范围：旋转 0.8°→3.5°、平移 0.043→0.20（fx±20% 时），曲线平滑无多峰，适合 Nelder-Mead/CMA-ES。
- 注意事项：碗底较平（fx ±5% 内难分辨）；fx-ξ-α 存在互补偿简并，联合空间预计是低残差山谷而非点状极小 —
  黑盒优化前建议先做 fx×ξ 2D 切片确认山谷方向，并考虑改为优化 FOV 曲线参数化（如 r(θ) 采样点）而非原始 DS 参数。
- 下一步：joint 黑盒优化（建议目标 = trans_ratio + λ·rot_err）；找 COLMAP 标定失败的场景做卖点对比。

### ④b 联合黑盒优化 ✅ 首轮完成 (2026-08-06)

`tools/rig_selfcalib_optimize.py`：Nelder-Mead 联合优化 (fx,ξ,α)，loss = 全 10 view-pair 的
trans_ratio + 0.05·rot_err，10 帧。结果（`outputs/fisheye_eval/selfcalib_opt/`）：
- init fx+15%（投影模型误差 8.4°）→ 64 evals 收敛：模型误差 **1.63°**，oracle ATE 0.083→0.019（GT 内参下限 0.0116）
- init 三参全偏（模型误差 19.5°）→ 120 evals（达上限）：模型误差 **1.48°**，ATE 0.192→0.019
- 确认简并山谷：两次收敛点参数各异（fx 高 4–8%、ξ 同向补偿）但投影模型等价 → 报告精度必须用
  模型角度差/下游指标，不能比原始参数。
- 遗留：收敛点离碗底还有 ~1.5°/ATE 1.6× 差距（碗底平坦所致）。改进方向：更多帧、两阶段细化、
  FOV 曲线参数化、λ 调参。
