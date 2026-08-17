# 少帧自标定实验:两帧 baseline 扫描 + 帧数标度(我们的方法 vs COLMAP)

日期:2026-08-14 · 数据:Insta360 X5 真实序列(理想等距真值 f=514.3744,详见 `real_fisheye_stage2_report.md` §1)
· 我们的配方:t30/f55 rig + 纯 trans 损失 + r(θ) 曲线 scale+shape 优化(§4.4-(3)),初值 f×0.85 + k1=+0.05(尺度与弯曲都错)
· COLMAP:OPENCV_FISHEYE + 有效盘掩码 + BA refine 全内参,同款初值(盆地内)
· 指标:模型角度差(两模型逐像素光线夹角均值,deg)

## 实验 1:两帧,baseline 扫描

第一帧固定为 0,第二帧 = gap(60/1.001 fps,gap 60 ≈ 1 s 步行)。`floor` = 出厂真值内参下的
trans 残差(共光心违反度,GT-free),其随 gap 单调下降反映 baseline 增大、归一化分母变大。

| gap(帧) | 时长 | ours 角度差 | ours 曲线 RMSE | trans floor | COLMAP |
|---|---|---|---|---|---|
| 15 | 0.25 s | 0.37° | 4.6 px | 0.1435 | **失败(0/2 注册)** |
| 30 | 0.5 s | 0.78° | 10.6 px | 0.0906 | 失败 |
| 60 | 1 s | 0.50° | 6.8 px | 0.0363 | 失败 |
| 120 | 2 s | **0.19°** | 3.2 px | 0.0242 | 失败 |
| 240 | 4 s | 0.50° | 7.9 px | 0.0108 | 失败 |
| 480 | 8 s | 0.55° | 7.1 px | 0.0048 | 失败 |

**结论**:
1. **我们的方法两帧就能标**(0.2–0.8°,与 10 帧的 0.34° 同量级);**COLMAP 两帧全灭**(任何 gap、盆地内初值,两视图 + 鱼眼 + 内参精调无法 bootstrap)。
2. **"baseline 越大越好"不成立**:精度对 gap 基本平坦(0.19–0.78° 的起伏在毛刺量级),连 0.25 s 的小 baseline 都够。信号来自"错误内参 → rig 视图畸变 → 网络位姿不一致",两帧×5 视图的 10 个视图对已经足以约束尺度+弯曲三参数。baseline 影响的是损失的动态范围(floor 从 0.14 降到 0.005),不是碗底位置。
3. 与 stage-2 §4.2c-5(clip5600 旋转主导失效)的关系:那里失效的原因是**平移/旋转比**低(旋转污染共光心残差的归一化),不是绝对 baseline 小——本实验 gap 15 平移虽小但旋转同样小,损失面依然健康。真正的门控量应是运动构成而非绝对位移。

## 实验 2:帧数标度(stride 60 固定)

| N | ours init A | ours init B | A/B 收敛 loss | COLMAP(同款初值) | COLMAP(GT 初值) |
|---|---|---|---|---|---|
| 2 | 0.50° | — | — | 失败(0 注册) | — |
| 3 | 2.43°(节点 −9%) | **0.30°** | 0.0337 / 0.0328(打平) | 失败 | — |
| 4 | 0.61° | — | — | 失败 | **失败**(GT 精确初值也无法重建) |
| 6 | 0.45° | — | — | 0.165°(6/6) | — |
| 8 | 1.48°(节点 −5%) | **0.29°** | 0.0482 / 0.0429(B 低) | 0.127°(8/8) | — |
| 10 | 0.34° | 0.70° | — | 0.090°(10/10) | — |

(init A = f×0.85+k1=+0.05,init B = f×1.15+k1=−0.04)

**结论**:
1. **COLMAP 的可用边界在 N≈6**:N≤4 无论初值(含 GT 精确初值)都无法重建——失败由视图数/匹配结构驱动;N≥6 后迅速回到 0.09–0.17° 的精度统治区。
2. **N=3/N=8 的"离群值"不是 N 的属性,是初值 A 的假极小**:两个坏解都偏小 5–9%(= 初值 A 的来路方向,从下方爬向真值时被半路浅假极小截住);换初值 B 后都到 0.29–0.30°。机制:损失是帧×视图对的平均,N 小 → 毛刺(±0.002)平均不下去,而真假解的系统区分度只有 ~0.005–0.01 → 区分度/毛刺比恶化,通路上长出假极小。N=3 最残酷:**错 9% 的曲线与正确曲线 loss 只差 0.0009(毛刺量级)**。
3. **多初值协议(已被数据检验)**:N=8 用"取低残差解"即可(0.0429<0.0482 → 选对);N=3 低残差规则失效(打平)→ 用**一致性规则**:多初值在曲线空间吻合(角度差 <0.5°)→ 接受;分歧 → 解不可信,加帧/换 clip。初值分歧本身 = 免费的 GT-free 告警。
4. **少帧区间(N=2–4)是我们的方法对 COLMAP 的净胜区**——与"特征无关"叙事(stage-2 §4.5)互补:除了特征失效场景,**视图预算受限**(两帧标定、快速现场核查)是第二个生存空间。

## COLMAP 调参(防审稿人质疑,2026-08-14 补充)

默认参数中对"少帧 + 前进步行 + 鱼眼"不利的门槛(pycolmap 4.1.1,`IncrementalPipelineOptions.mapper`):
`init_min_tri_angle=16°`(针孔时代启发式)、`init_max_forward_motion=0.95`(拒绝前进主导的初始化对——我们的相机恰是前进步行)、`init_min_num_inliers=100`、`min_model_size=10`(<10 张图的子模型被丢弃)、`abs_pose_min_num_inliers=30`、`min_num_matches=15`。

调参 preset(`tools/real_colmap_baseline.py --preset relaxed`):`init_min_tri_angle=4`、`init_min_num_inliers=50`、`init_max_forward_motion=0.99`、`min_model_size=2`、`abs_pose_min_num_inliers=15`、`min_num_matches=10`。另测 `relaxed_matcher`(+guided matching、affine SIFT、DSP)。

| N(stride 60) | 默认 | relaxed | relaxed_matcher |
|---|---|---|---|
| 2(gap 15–480 全部) | 失败 | **失败**(极限放松 init_tri=1°/inl=15/fwd=1.0/model=2 仍"bad initial pair") | 失败 |
| 3 | 失败 | **0.432°** | 1.034° |
| 4 | 失败 | **0.103°** | nan(退化解) |
| 6 | 0.165° | 0.354°(放松有代价) | — |
| 10 | 0.090° | 0.098° | — |

**结论**:
1. N=3/4 的失败确实是参数问题(针孔时代初始化门槛),调参后恢复 0.1–0.4° —— 论文里 COLMAP baseline 必须用 relaxed 版本报 N=3/4,否则站不住;
2. **N=2 的失败是结构性的**:所有阈值放到底、COLMAP 自身的兜底放松也触发,两视图初始化仍被几何检验拒绝("bad initial pair")——**两帧净胜区经受住了调参检验**;
3. relaxed_matcher(引导匹配+仿射 SIFT)在鱼眼上反而更差(N=4 退化出 nan),弃用;
4. 协议建议:N≤4 报 relaxed,N≥6 报默认(relaxed 在 N=6 有精度代价 0.165→0.354°),或统一报两者取优并注明。

## Caveats

- 全部在同一场景(特征丰富大厅)、clip0 段、单一 rig 配方下测得;少帧假极小的发生率需要多 clip 统计。
- COLMAP 用的是 pycolmap 默认 incremental mapper 选项;专门调参(降低 init 门槛、改 two-view init 策略)可能改善其少帧表现,结论限定为"默认配置"。
- ours 每次 run ≈ 2–4 分钟(80 evals);COLMAP 成功时 ≈ 4–5 s。

## 产物

- ours:`outputs/real_fisheye/selfcalib/ss2f_gap{15,30,60,120,240,480}.json`、`ssN{3,4,6,8}_s60.json`、`ssN{3,8}_s60_b.json`(init B 复核)
- COLMAP:`outputs/real_fisheye/colmap_2f_gap*/`、`colmap_N{3,4,6,8}_s60/`、`colmap_N4_gtinit/`
- 日志:`outputs/real_ss2f_*.log`、`real_ssN*.log`、`real_colmap_*.log`
