# Hilti-Trimble 2026 报告：大尺度真实鱼眼上的三步闭环（VO 上限 → 自标定 → 下游传导）+ COLMAP 基线

日期：2026-08-18 · 硬件：RTX 4090 48GB · 环境：conda `pi3x` · 分支：`fisheye-stage1`

目的：把在 Insta360 X5（无 GT 位姿）和 Replica 仿真上建立的自标定配方与结论，搬到一个
**带独立第三方 GT 的大尺度真实数据集**上验证。核心三问：
① 官方标定下 Pi3X VO 的轨迹精度上限是多少；
② 我们的 GT-free 自标定能否从头恢复出与 Kalibr 一致的 r(θ)；
③ 自标定误差传导到下游 ATE 的代价有多大。

## 1. 数据集选型与格式

候选比较（搜索结论）：

| 数据集 | 相机 / FOV | GT | 适用 |
|---|---|---|---|
| **Hilti-Trimble SLAM Challenge 2026**（选定） | **Insta360 ONE RS 1-Inch，双 200° 鱼眼**（与我们 X5 同 regime） | LiDAR-inertial 轨迹（cm 级）+ **Kalibr 标定** | 标定对表 + ATE，主力 |
| Oxford Spires | Alphasense 126°×92°（中等鱼眼） | cm 轨迹 + mm TLS 点云 | 大尺度室外补充 |
| FIORD | 同款 Insta360 ONE RS，200° | Faro TLS 点云（无轨迹 GT） | 重建评测 |
| KITTI-360 | 车载侧向 2×185° | GT pose + LiDAR | 车载泛化 |

Hilti-Trimble 2026（HF: `Hilti-Research/hilti-trimble-slam-challenge-2026`，本地
`/home/asus/datasets/hilti_trimble_2026/`）：

- 30 条序列，建筑工地多楼层；ROS2 sqlite bag（3–7GB/条）：cam0/cam1 压缩 JPEG
  1472×1440 @30Hz + IMU 1kHz。**rolling shutter**。
- 标定 `camera_calibration/kalibr_imucam_chain.yaml`：**KB4/equidistant**（=OpenCV fisheye），
  cam0 fx≈465.30, cx≈730.0, cy≈720.1, k=[0.0258,−0.0109,−0.0017,0.0001]；EUCM 原生参数在注释中；
  含 cam0↔cam1 与 IMU 外参、时移，附原始 AprilGrid 标定 bag。
- 实测图像圆半径 ~760–800px（KB4 推算 r_max≈794 @θ≈100° 一致）：**圆形视场内切 + 黑角**，
  与 X5 数据同 regime。
- GT：`groundtruth/*.txt` TUM 格式（xyzw 已验证），**cam0→map**，30Hz；时间戳整体 +10000s；
  每条缺开头 ~2–5s。
- 场景特性：大片弱纹理混凝土；**采集员头盔常驻画面上方**（相机系刚性遮挡，见 §4）。

本报告全部实验用最短序列 `floor_6_2025-07-07_run_1`：76.1s / 2283 帧，GT 覆盖 74s / 2189 位姿，
路径 72.2m，范围 30×10m 单层环路。

工具（新增/泛化，均在 `tools/`）：

| 文件 | 作用 |
|---|---|
| `hilti_extract_bag.py` | 无 ROS 依赖抽帧：sqlite 直读 + CDR 解析 → jpg + header 时间戳 |
| `hilti_run.py` | undistort（KB4）→ Pi3XVO 滑窗 / 单前传 → GT 时间插值（slerp）→ ATE/RPE/RRA/RTA + 轨迹图；`--intrinsics_json` 可换任意标定 |
| `real_selfcalib_curve.py`（泛化） | 新增 `--gt_json`（KB4 参照）/ `--img_dir` / `--supersample` |
| `real_colmap_baseline.py`（泛化） | 新增 `--gt_json` / `--img_dir`（disk mask 几何合成）；GT 曲线支持 KB4 |

标定 json 存于 `/home/asus/datasets/hilti_trimble_2026/calib/`（kalibr_kb4 / selfcalib / badcalib / colmap）。

## 2. 第一步：官方标定下的 VO 上限

配置：cam0，stride 3（10Hz，761 帧），Kalibr KB4 undistort 到 504×504 / 90° 中心针孔，
`Pi3XVO` chunk 64 / overlap 16。输出 `outputs/hilti/floor6_run1_kalibr/`。

**结果：ATE 0.354 m / 72 m 路径（0.49%）**，RPE 1.6cm / 0.24°，RRA@10 94.2%，环路与 GT 几乎重合。

### 2.1 误差构成

- 局部 10s 窗口（各自 Sim3 对齐）ATE **4.0 cm**（max 7.1）⇒ 模型/标定/undistort 都不是瓶颈；
  0.35m 全部是滑窗拼接的低频累计漂移（走环路但无闭环机制）。
- 0.5% 漂移率对纯视觉、无 IMU、无 BA 的前馈 VO 属正常水平。

### 2.2 消融（都压不下去 ⇒ 0.35m 是该管线的漂移 floor）

| 配置 | ATE | RRA@10 | 备注 |
|---|---|---|---|
| VO c64/o16（基线） | **0.354 m** | 94.2% | 最优 ATE，定为标准配置 |
| + pose 注入 | 0.392 m | 95.4% | 无提升 |
| VO c128/o32 | 0.433 m | 99.6%（@15=100%） | 旋转一致性最好，ATE 略差 |
| 单次全局前传（381 帧 @5Hz） | 8.85 m | 36% | **崩溃**：超出 Pi3X 有效上下文，大尺度必须滑窗 |

改进绝对 ATE 的方向 = chunk 位姿上加轻量 pose-graph/闭环（工程项，backlog）。
对标定研究而言 0.354m 即参照基线，标定对比看相对差值。

### 2.3 顺手修掉的上游 bug（`pi3/pipe/pi3x_vo.py`）

`_apply_sim3_to_poses` 原来直接 `sim3 @ pose`，把 Sim3 的**尺度乘进位姿旋转块**
（chunk 逐段累计，本序列旋转块尺度漂到 0.24×，矩阵非正交）⇒ 所有旋转指标为伪值
（最初 RRA 37.7°；位置/ATE 不受影响），且污染 `inject_condition=['pose']` 的先验注入。
修复：按 det^(1/3) 归一化旋转块。修复后 RRA_mean 37.7°→3.6°。

## 3. 第二步：自标定 vs Kalibr 对表

clip：frames 665–1265（10 帧 × stride 60 = 2s 间隔；按 GT 20s 窗口扫描选出 rot/trans 最低的窗口
0.34 rad/m）。配方 = X5 验证版：border-free rig t30/f55、knots 16/32/48/64°、
scale_shape（log-scale + 2 个 Gram-Schmidt 正交 shape 模态）、supersample 4、多初值
（A: f×0.85+k1=+0.05；B: f×1.15+k1=−0.04）。输出 `outputs/hilti/selfcalib/`。

### 3.1 trans 通道失效与诊断（本报告最重要的方法学发现）

标准 trans loss 直接翻车：A→−6~−10%（ang 2.06°），B→+8~+14%（ang 3.35°），
**两初值不一致且收敛 loss 均低于 Kalibr-GT floor（0.0900）** —— 共识检验正确报警。

1D 尺度扫描（±20%，两通道同录，`scale_scan_665_s60.json`）：

- **trans：无清晰 bowl**（非单调、min 在 +5%、+17.5% 处次低）——通道确认损坏；
- **rot：干净 bowl，中心在 GT±2.5%**（0.80: 8.2° → 1.0: ~3.9° → 1.2: 6.3°）。

**GT-free 检测复盘**（探针脚本一次前传实测）：

| 信号 | 结果 | 结论 |
|---|---|---|
| motion gate（ratio<2 & parallax>0.01） | ratio **0.25**，parallax 1.1 rad → **通过** | **gate 必要非充分**：新失效模式（相机系刚性遮挡=头盔 + 弱纹理 + RS），非旋转主导型 |
| per-view 残差 | 头盔视图（idx3 上仰）rot 反而最低 1.61°（其他 3.1–4.0°） | 污染不以单视图异常形式出现 |
| 残差绝对水平 | rig rot err 3.1–4.0°/view vs 健康带 0.5–1.2° | **1 次前传即可见的低 SNR 预警** |
| 1D bowl 探针（~9 evals/通道） | trans 无 bowl / rot bowl 在 GT | **实际有效的通道选择器** |
| 多初值共识 + cross-channel veto | trans 两解互斥且被 rot 通道否决（trans 最优点 rot 3.8–4.3° ≫ rot 自身 min 3.15°）；rot 解的 trans=0.077 在 trans ripple 内 → 通过 | 事后免费兜底 |

**修订后的操作协议：残差水平检查 → bowl 探针选通道 → NM → 共识 + cross-channel veto。**
（"channel roles invert with motion composition" 在第三个数据域复现，且这次 GT 是独立第三方标定。）

### 3.2 rot 通道结果：恢复 Kalibr 到 0.27°

| θ | Kalibr r [px] | self-calib r [px] | 误差 |
|---|---|---|---|
| 16° | 130.2 | 129.8 | −0.4（−0.3%） |
| 32° | 261.7 | 264.4 | +2.8（+1.1%） |
| 48° | 394.6 | 398.9 | +4.4（+1.1%） |
| 64° | 526.1 | 528.0 | +1.9（+0.4%） |

**r-RMSE 2.8 px，ang 0.27° mean / 0.54° max（≤64° 内场域）**；收敛 rot 3.15 < GT floor 3.93。
init B 卡死（3.94°，收敛 loss 4.03 > floor）→ lowest-residual 规则无歧义选 A，失败自暴露。
与 Replica（0.10°）、X5（0.34°）同档。对比图 `outputs/hilti/selfcalib/rtheta_vs_kalibr.png`。

## 4. 第三步：下游 ATE 传导（四点）

self-calib 曲线 LS 拟回 KB4（fx 465.0, k1 +0.065, k2 −0.043；拟合残差 1.4px，下游 undistort
只用 θ≤55° 完全在标定覆盖内），同 pipeline 换标定重跑：

| 标定 | 标定误差 (≤64°) | 全局 ATE | 局部 ATE (10s) | RTA@5 |
|---|---|---|---|---|
| Kalibr | 0° | 0.354 m | 4.0 cm | 77.8% |
| COLMAP dense40（§5） | 0.115° | 0.358 m | 4.0 cm | 77.9% |
| **self-calib** | **0.27°** | **0.543 m** | **4.3 cm** | 69.5% |
| bad calib（trans 失败解，对照） | 3.35° | 1.182 m | 6.0 cm | 51.4% |

- **单调传导在大尺度真实数据复现**（四点全指标保序，零交换）——Replica"monotonicity is the
  invariant"再验证。
- **0.27° 局部几乎免费（+0.3cm）**，但全局 +53%：滑窗拼接对局部小误差做非线性放大
  ⇒ **长序列拼接管线下标定精度的下游价值高于单前传场景**；free zone 边界收窄到 0.1–0.3°。
- 对照组即警示案例：若无 bowl 探针/共识直接采信 trans 解，下游差 3.3×。

## 5. COLMAP 基线：控制实验解耦"帧数 vs 基线"

`real_colmap_baseline.py`（OPENCV_FISHEYE + disk mask），输出 `outputs/hilti/colmap_*/`。
初始扫描（固定 20s 窗口）把帧数和基线捆在一起变，后补两组控制实验解耦（均 ×1.15 in-basin 初值）：

**Exp A：固定 N=10，控制帧间基线**

| 基线 | 注册 | r-RMSE |
|---|---|---|
| 0.23s | 10/10 | 0.6 px |
| 0.5s | 10/10 | 2.9 px |
| 0.7s | 10/10 | 1.0 px |
| 1.0s | 10/10 | 3.8 px |
| **1.5s** | **5/10** | **231 px（崩溃）** |
| 2.0s | 2/10 | 发散 |

**Exp B：固定基线 0.5s，控制帧数**

| N | 注册 | r-RMSE |
|---|---|---|
| **5** | 5/5 | **0.6 px** |
| 10 | 10/10 | 2.8 px |
| 15 | 15/15 | 3.0 px |
| 20 | 20/20 | 2.5 px |
| 28 | 28/28 | 1.9 px |
| 40 | 40/40 | 1.2 px |

**结论：COLMAP 的成败几乎完全由帧间基线（可匹配性）决定，与帧数基本无关**——
0.5s 基线下 N=5 就能到 0.6px；固定 N=10 时基线 ≤1.0s 可用、≥1.5s 崩溃。
（早前"10 帧崩溃"实为"2s 基线崩溃"；固定 20s 窗口的初始扫描里 15f/1.5s 是**静默失败**：
15/15 全注册、无警报、外场 +255px——无自检能力的实证。）

其他要点：

- **初值依赖不变**：裸默认初值（3.8×GT）任何帧数都崩（2/40）；需要 in-basin（±15% 验证可用）。
- 附：relaxed + Kalibr 精确初值也救不回 2s 基线（3/10, 1.50°）。
- **与我们的对比轴修正为基线轴**：我们在 2s 基线达到 0.27°（rmse 2.8px）≈ COLMAP 在
  0.5–1.0s 基线的水平，而 COLMAP 在 ≥1.5s 基线崩溃；X5 few-frame 实验又表明我们的精度
  对基线不敏感（0.25s–2s 平坦）。⇒ **我们赢在"帧间可匹配性差"的场景**（大基线/低帧率/
  快运动/弱纹理），COLMAP 赢在"能匹配"的一切场景（哪怕只有 5 帧），前提是有 in-basin 初值。

## 6. 基线窗口的两面性：我们在大基线下也会失败吗？（会——但可结构性修复）

问题：COLMAP 小基线失败（X5 纯旋转，三角化退化）+ 大基线失败（§5，匹配断裂）= 有限工作窗口
[~0.1s, ~1.0s]。我们在大基线端是否同样失败？

**4s 基线测试（N=10 stride 120，COLMAP 同条件 "no reconstruction"）：**

| 模式 | 扫描 rot 通道 | NM (A / B 初值) | GT floor |
|---|---|---|---|
| 联合前传（默认） | 16–25° 纯噪声，无 bowl | **失败**：6.2° / 5.5°，共识不一致 | 19.9° |
| **per-frame 前传**（`--per_frame`） | **干净 bowl，中心在 1.000（0.66°）** | **0.62° / 0.57°**，双初值均恢复 | 0.66° |

- **联合前传在 4s 基线确实失败**——但机制与 COLMAP 不同：不是帧内约束失效，而是 Pi3X 对
  几乎不共视的帧做联合前传时跨帧注册崩溃、污染帧内 per-view 位姿（GT floor 3.9°→19.9° 即证）。
  失败同样可自检（残差超健康带 5×、无 bowl、共识失败）。
- **per-frame 模式结构性切断污染**：每帧的 rig 视图单独过网络（帧内永远共视 by construction），
  rot 残差回到健康带（0.66° vs 联合 2s 的 3.9°，反而更低），双坏初值端到端恢复到 0.57–0.62°。
- **修正后的不对称结论**：COLMAP 的小基线失败是结构性的（三角化需要视差，无解）；我们的
  大基线失败是前传模式的 artifact（per-frame 即除）。⇒ COLMAP 只在有限窗口工作；
  我们覆盖零基线（纯旋转，X5 最佳战绩 0.16–0.21°）、常规基线、到任意大基线（per-frame 模式）。

**基线轴全景对比**（我们 = rot 通道 + 标准 recipe；[X5] 标注的行来自 Insta360 X5 域，其余为 Hilti）：

| 帧间基线 | COLMAP | 我们 | 胜者 |
|---|---|---|---|
| ~0（纯旋转）[X5] | **静默失败**：9/9 注册无警报，2.7–3.1°（三角化退化，结构性） | **0.16–0.21°**（最佳战绩，rot 通道近无偏） | 我们 |
| 0.5s | **工作区**：N=10 rmse 2.9px；dense40 0.115°，30s 内 | **0.12°**（rmse 3.1px；lowest-residual 选 A） | 相当（COLMAP 更快，我们同精度） |
| 1.0s | 工作区：rmse 3.8px | （未单测） | — |
| 1.5s | **静默失败**：15/15 全注册、无警报、rmse 136px（外场 +255px） | **1.19°**（可用但退化；lowest-residual 选 A） | 我们 |
| 2.0s | **崩溃**：2/10 注册；relaxed+Kalibr 精确初值也只 3/10（1.50°） | **0.27°**（联合前传，双初值协议） | 我们 |
| 4.0s | **no reconstruction**（最彻底失败等级） | 联合前传失败（可自检）→ **per-frame 模式 0.57–0.62°** | 我们 |

我们跨基线的精度散布（0.5s: 0.12° / 1.5s: 1.19° / 2s: 0.27° / 4s per-frame: 0.57–0.62°）
非单调，属 per-clip 抖动（不同 stride 取到不同帧内容），量级与 X5 平坦区间（0.2–0.8°）一致。
另一致现象：**init B（+15%）在每个基线上都卡在 +13~16%**（Hilti rot 通道的 basin 上侧偏窄），
但每次都被 lowest-residual 规则正确淘汰——多初值协议是必需品而非装饰。

附加维度（不随基线变化）：初值——COLMAP 需 in-basin（±15% 可，裸默认任何帧数崩溃），
我们 ±15%+弯曲扰动可收敛且失败可自检；失败模式——COLMAP 在窗口边界（~0 与 1.5s）均为
**静默失败**（无警报），我们的失败全部可被 残差水平/bowl 探针/共识+veto 捕获。
- 意外收获：per-frame floor（0.66°）远低于联合前传 floor（3.9°）——弱纹理场景里跨帧上下文
  一直在拖累位姿质量；**per-frame 模式可能在常规基线上也优于 0.27°，待验证**。
- **per-frame ≠ 单张照片标定**（N=1 实测仍失败）：3 个单帧的 rot bowl 最低点各在
  +2.5% / 0% / +10%（per-view/per-scene 静态偏差无法在单帧内平均），10 帧损失聚合后才居中 GT。
  帧的两个角色分离：跨帧**网络上下文**（弱纹理下有害，per-frame 模式移除）vs 损失层面的
  **多帧平均**（必需，保留）。per-frame 降低的是帧间共视要求，不是帧数要求
  ⇒ 推论：同一相机在不同地点的零散照片亦可标定（未验证）。

### 6.1 初值鲁棒性：两个方法都是局部方法，但我们有免费的全局化路径

事实盘点：

- **COLMAP 同样需要 in-basin 初值**：裸默认（1.2×宽度 ≈ 3.8×GT）任何帧数都崩（2/40）；
  X5 测得其 basin ~[0.6×, 2.0×]，我们 ~[0.85×, 2.0×] —— 无 basin 优势（双向成立）。
- Hilti 上我们的 rot 通道 basin 上侧偏窄：**init B（+15%）在 0.5/1.5/2/4s 每个基线都卡在
  +13~16%**，但四次全部被 lowest-residual 规则正确淘汰（B 的收敛残差始终高于 A）。

初值问题的分层解决（鱼眼场景下 ①+② 实际消除该问题）：

1. **圆盘几何先验（免费）**：f ≈ r_圆盘/θ_max。Hilti 实测 794px / 1.745rad = **455，
   与真值 465.3 差 −2.2%**——黑边几何 + 镜头 FOV 规格直接落在 basin 中心；COLMAP 不利用此信息。
2. **宽域 1D bowl 扫描（~13 evals / 3–4 分钟）**：在 0.5×–2× log 网格上全局定位 basin 再起
   NM——尺度是简并主轴，我们的 per-eval 便宜到可以全局扫（COLMAP 的对应物 = focal sweep，
   每试验一次完整 SfM）。
3. **多初值 + lowest-residual/共识**（协议已有）：有效 basin = 并集，失败自检。
4. **学习型初值（备选）**：Pi3X ray head（`recover_intrinsic_from_rays_d`）反解粗内参。

## 7. 结论与后续

1. 三步闭环全部打通：Kalibr 上限 0.354m（漂移 floor，局部 4cm）→ 自标定 0.27°/2.8px →
   下游 +0.19m（局部几乎无损）；单调传导 + free zone 0.1–0.3°。
2. 方法定位：**帧充足 + 有初值 → COLMAP；帧少/基线大/纹理弱/无初值先验 → 我们**，
   且我们的失败可自检。
3. 协议修订：motion gate 必要非充分；**bowl 探针前置**为标准通道选择步骤。
4. 后续候选：12 月长序列（几百米/跨楼层）验证尺度稳定性；多序列重复自标定看 0.27° 散布；
   chunk 位姿 pose-graph/闭环压绝对 ATE；Oxford Spires（126°）/ FIORD（TLS 点云）补充评测。
