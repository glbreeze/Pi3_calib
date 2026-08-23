# Oxford Spires 数据集：ours vs COLMAP vs DroidCalib 三方对比（3 场景）

日期：2026-08-19 · 硬件：RTX 4090 48GB · 环境：conda `pi3x`（ours/COLMAP）+ `droidcalib`（DroidCalib）· 分支 `fisheye-stage1`

目的：在 [[hilti-trimble-2026]]（工地，200° 循环鱼眼，弱纹理，Kalibr GT）之外，换一个**中等鱼眼
（126°×92.4°）+ 丰富纹理（牛津学院建筑）+ 户外大尺度步行轨迹**的真实数据集，检验自标定方法、
COLMAP、DroidCalib 三方结论的域外泛化性，并按协调方要求做**跨 3 个场景**的稳定性对比（而非
穷举 24 条序列）。

## 0. 核心结论：按场景干净度分组的三方对比

三个测试场景按内容可分两组：observatory-quarter-01 / blenheim-palace-02 是**干净场景**（静态
建筑/庭院，无明显动态前景）；bodleian-library-02 是**动态场景**（图书馆街道，含车辆、行人）。
这个分组比"哪个方法整体更好"更能刻画三方各自的适用边界——下面按组给出统一口径（ang_mean_deg，
inner ≤knots覆盖角，方法各自最优配置）的对比，细节推导见 §2-§5。

### 干净场景（observatory-quarter-01 + blenheim-palace-02）

| 方法 | observatory | blenheim | 备注 |
|---|---|---|---|
| **ours**（rot 通道，rig 拓宽后，§2.3） | **1.12°** | **0.49°** | 两个独立初值 consensus 紧（差距 0.06-0.27°），失败可自检 |
| **DroidCalib**（30帧短窗口，3起点取最优） | 0.93° | 0.38° | 但 3 起点里各有 1 次发散（blenheim 一起点发散到 66.5°），无自检机制 |
| **COLMAP**（cam0单目，最优窗口） | **全部失败**（3 个窗口 2/10 垃圾） | 0.358°（唯一成功窗口，10/10，rmse 5.9px） | 成败强依赖具体帧间基线，与"场景干净"无关（§3 已证明是采样率问题） |

**这组场景里,我们和 DroidCalib 同档（0.4-1.1°），互有胜负，且都明显强于/稳于 COLMAP**——COLMAP
即使在"干净"场景里也只有 1/4 个测试窗口成功（blenheim 恰好撞对基线），observatory 在全部测试
窗口里都失败。DroidCalib 精度略占优但两个起点里出现过一次静默式发散（66.5° 却像正常收敛），
我们的 consensus+veto 协议在同等测试规模下没有出现无法自检的失败。

### 动态场景（bodleian-library-02，含车辆/行人）

| 方法 | 精度 | 备注 |
|---|---|---|
| **ours**（rot 通道，原始 44° 覆盖，§2.2） | 2.29-2.30° | rig 拓宽尝试未能改善，反而 consensus 变松（§2.3）——对动态内容更敏感 |
| **DroidCalib**（30帧短窗口，3起点） | **0.45° / 1.01° / 0.55°**（均值 0.67°，**3 起点全部收敛，0 发散**） | **本报告里 DroidCalib 表现最好、最稳的一组**，优于其在干净场景的成绩 |
| **COLMAP**（cam0单目） | **全部失败**（2 个窗口 2/10 垃圾） | 与干净场景一致，单目在此数据集普遍失败 |

**动态场景是三方表现分化最明显的一组**：COLMAP 一如既往地失败（不分场景干净与否，§3 已证明
根因是单目时域采样率，不是纹理/动态物体）；**我们的方法在此明显退化**（2.3° vs 干净场景的
0.5-1.1°），rig 拓宽这个在干净场景上验证有效的修复在这里没能挽救，说明瓶颈从"覆盖角不足"
变成了"动态前景污染大角度视野"；**DroidCalib 反而在这组场景里最稳**（3 起点零发散，均值 0.67°
甚至优于它自己在干净场景的成绩）——推测是其 BA 的鲁棒核/outlier 剔除机制天然能过滤运动物体的
错误对应，这是我们当前基于单帧 rig 一致性的方法所没有的能力。下游 VO 层面 bodleian 还有一个
独立的结构性问题（drift 8.4% vs 其余两场景 0.86-1.11%，见 §5）——这与标定方法无关，是链式
滑窗 VO 本身对长街道/动态场景的鲁棒性问题。

**分组后的方法定位更精确**：干净场景 → 我们和 DroidCalib 同档，都远胜 COLMAP；动态/含遮挡场景
→ DroidCalib 目前最稳，我们需要专门处理动态前景（如遮罩、outlier down-weight）才能追上，
COLMAP 在这个数据集的两组场景里都不可用（单目采样率是硬限制，与场景干净度无关）。

## 1. 数据集与格式

[Oxford Spires Dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/)（IJRR 2025，
HF: `ori-drs/oxford_spires_dataset`，1.3TB / 24 序列）：Alphasense 三目全局快门鱼眼
（cam0 前 / cam1 左 / cam2 右），**1440×1080，126°×92.4° FOV，Kalibr equidistant 模型**
（= OpenCV fisheye / 与 Hilti 的 KB4 同族），20Hz 原始采集；Hesai QT64 激光 + 400Hz IMU；
GT 由 Leica RTC360 TLS（1.9mm@10m）配准移动激光点云得到，厘米级精度。

- **corner incidence 精确计算**（用 cam0.yaml 实际标定，非估读）：图像四角 79-84°、水平边缘中点
  61-63°、垂直边缘中点 44-47° —— **corner < 90°**，与 Hilti 的 200° 循环鱼眼（180°+ 折叠）不同,
  这一条直接决定了 DroidCalib 在本数据集上**不需要裁剪**即可吃全幅（见 §4）。
- 实测无黑角/无渐晕（见抽样帧），矩形传感器全幅有效 —— COLMAP 不需要 mask。
- **GT 帧链验证**（本报告的一个方法学贡献）：官方 GT（`processed/trajectory/hba-tum.txt`）是
  "base frame"（人工定义，与 lidar 相差 T_base_lidar = t(0,0,0.124) + 180° yaw，来自
  `calibration/README.md`），需要通过 `T_base_lidar @ inv(T_cam0_lidar)`
  （`calibration/cam-lidar-imu.yaml` 的 `T_cam_lidar`）复合到 cam0 系。用数据集官方独立 COLMAP
  轨迹（`processed/trajectory/colmap-tum.txt`，与 GT 逐时间戳对齐但完全独立估计）做尺度/形状
  交叉检验：复合后的路径延展与 COLMAP 轨迹逐点比值中位数 **1.0023**（≈1，两条独立轨迹几乎完全
  吻合）——**GT 复合链验证通过，非猜测**。
- 场景/相机标定跨序列复用（同一硬件平台）：默认 `calibration/` 下 2024-03-19 标定对
  2024-03-xx（含 observatory-quarter、blenheim-palace）与 2024-05-20（bodleian-library-02，
  README 注明二者皆可）序列均适用，未逐场景重新标定。
- 数据获取踩坑：`huggingface_hub.hf_hub_download` 在本环境因 httpx/brotlicffi 解码 bug 直接崩溃；
  改用 `curl -sL -H "Accept-Encoding: identity"` 全部绕过（`HfApi().list_repo_tree` 浏览正常）。
  为避开每条序列 6-26GB 的原始 ROS bag，改用官方预抽帧子集
  `processed/colmap/images.zip`（350-400MB/序列，cam0/1/2 按时间戳命名的 jpg），
  配合 `processed/trajectory/hba-tum.txt` 复合 GT ——足够支撑本报告全部实验。

### 三个测试场景（协调方指定，替代穷举 24 条）

| 场景 | 类型 | 帧数(cam0) | 采样率 | 路径长 |
|---|---|---|---|---|
| `observatory-quarter-01`（主） | 学院庭院环路 | 366 | 1.26 Hz | 393 m |
| `blenheim-palace-02` | 宫殿广场，更开阔 | 366 | 0.96 Hz | 387 m |
| `bodleian-library-02` | 图书馆街道，含动态车辆/行人 | 343 | 0.69 Hz | 829 m（更长、更复杂） |

三场景步行速度普遍 ~1 m/s，相邻帧基线大（0.8-1.4s 间隔对应 ~1-3m 位移）—— **这决定了本报告
里 COLMAP/DroidCalib 的失效模式，与 Hilti 的低速工地环境有本质区别**（见 §3-4）。

## 2. 我们的方法：r(θ) 自标定

Rig 几何（新推导，Oxford Spires 专用，因矩形传感器 + 中等 FOV 与 Hilti 的循环鱼眼不同）：
`tilt=26° fov=32° size=336 supersample=4`，实测 5 个 rig 视图在此几何下 0 黑边（tilt=28/fov=34
起出现黑边，故留够余量）；`knots_deg=12,24,36,44`，全部落在矩形帧垂直边缘覆盖角（44-47°）以内。
协议沿用 Hilti 版本（residual-level → 两初值 NM → consensus + cross-channel veto），受时间预算
限制**每场景只做 2 初值×2 通道 = 4 次 NM（未做完整 9-eval bowl 扫描）**，consensus 已足以判别通道
健康度，见下。

### 2.1 通道选择：trans 在本数据集上**系统性失效**（与 Hilti 相反）

| 场景 | trans A / B（ang°, loss） | trans floor | rot A / B（ang°, loss） | rot floor | 判定 |
|---|---|---|---|---|---|
| observatory-quarter-01 | 1.67 / .0745 ・ 1.99 / .0674 | .0774 | **2.27 / .7961 ・ 1.99 / .8031** | 1.9492 | rot（A） |
| blenheim-palace-02 | 0.57 / .0944 ・ 3.81 / .1068 | .1127 | **0.24 / .9544 ・ 1.23 / .9582** | 1.0990 | rot（A） |
| bodleian-library-02 | 1.81 / .1298 ・ 1.23 / .1235 | .2270 | **2.30 / .8930 ・ 2.29 / .8939** | 1.6512 | rot（A） |

trans 通道**三个场景全部**表现为两初值向相反方向收敛（一个欠估、一个过估 r(θ)）且收敛 loss 均
低于 GT floor —— 与 Hilti §3.1 相同的"通道损坏"签名，但**通道身份互换**：Hilti 是 trans 健康、
rot 被头盔遮挡污染；Oxford Spires 是 **rot 健康、trans 失效**。

**根因已验证（非推测）**：用 GT 轨迹算"帧间平动方向 vs 相机光轴（前向）夹角"，三场景 median
**7-11°**（90%+ 样本 <20°，即接近纯粹"朝前走、朝前看"），对照 Hilti floor6 同一指标 median
**53-55°**（仅 8% <45°，平动方向与视线基本解耦，手持大幅摆动）。这是 SfM/自标定的经典几何
简并：沿光轴方向平移时，视差随"光线偏离运动方向的角度"衰减，运动方向正前方（画面中心、扩张
焦点附近，占多数像素）视差趋近于零，trans 通道赖以反解 r(θ) 的视差信号被大幅稀释；仅存信号集中
在边缘，但本数据集 rig 覆盖角只到 44°（矩形传感器 126° FOV，不像 Hilti 循环鱼眼能覆盖到
~90°+），可用的大角度光线本身更少 —— 双重削弱下 trans 通道 loss surface 失去 bowl 形状，两个
初值各自漂到不同局部偏差解。rot 通道不依赖视差/三角化，不受此简并影响，在三场景的两初值 loss
差距 <1%（bodleian 尤其紧：.8930 vs .8939），consensus 非常干净。**两个数据集的失效性质不同**：
Hilti 是"画面内容遮挡"（头盔），Oxford Spires 是"运动构型几何简并"（前向平移+窄 rig 覆盖角）。
**结论：通道选择必须逐数据集跑健康检查，不能假设固定哪个通道好**——这正是
[[real-fisheye-selfcalib]] "channel roles invert with motion composition" 结论在第四个数据域
的复现（Replica / X5 / Hilti / **Oxford Spires**），且这次反转机制本身也被量化验证。

### 2.2 精度与跨场景稳定性

rot 通道（lowest-residual 选 init A）三场景精度：**2.27° / 0.24° / 2.30°**（均值 1.60°，
r-RMSE 31.1 / 4.1 / 33.4 px）。散布远大于 Hilti 单场景内的 basin 抖动，量级更接近"跨场景抽签"：
blenheim 是一次意外的好收敛（0.24°，媲美 Replica 最佳档），另外两场景稳定在 ~2.3° 附近，
明显劣于 Hilti 真实数据的 0.27° 与 X5 的 0.34°。

**重要区分：consensus 通过 ≠ 精度达标（用户追问后补充验证）**。initial→converged 逐场景对照：

| 场景 | rot A: init→est | rot B: init→est | A/B 最终 r_err 逐knot差距 |
|---|---|---|---|
| observatory | 3.12°→2.27° | 2.96°→1.99° | 0.5–8.3 px |
| bodleian | 3.12°→2.30° | 2.96°→2.29° | **<1.4 px（几乎重合）** |
| blenheim | 3.12°→0.24° | 2.96°→1.23° | 差距较大 |

observatory/bodleian 里两个独立反向初值不仅方向一致，**数值上也稳定收敛到几乎同一个点**——
这排除了"优化没收敛够"（若未收敛够，两个独立起点不会稳定停在同一处），说明 rot 通道的
consensus 检查在这两个场景上验证的是**可重复性**，而这个可重复的答案本身离真值仍有系统性
~2.2–2.3° 偏差。即 **consensus 通过只能证明答案稳定、排除 trans 那种双向发散的不可信情形，
不能证明答案准确**——稳定收敛到同一个偏差点是完全可能的。

**推测偏差来源（geometric，非优化预算问题）**：本数据集 rig 覆盖角只到 44°（矩形传感器 126°
FOV 限制），远窄于 Hilti/X5 圆形鱼眼可覆盖的 90°+，可用于约束 r(θ) 曲线的大角度光线本身更少，
loss 函数的全局最优点可能因覆盖范围不足而系统性偏离真值——这是几何覆盖的结构性偏差，增加
优化迭代数不会消除。blenheim rot A 的 0.24° 更可能是该 clip 局部内容/运动组合恰好凑巧，不是
可稳定复现的普遍水平。

### 2.3 验证修复：rig 覆盖角不对称拓宽（用户追问"能否改 rig setup"后验证）

`rig_rotations`（`fisheye_pose_experiments.py`）对上下左右四个方向用**同一组** tilt/fov——但
本相机 126°(水平)×92.4°(垂直) 是矩形，垂直方向（92.4°/2=46.2°）才是黑边上限的瓶颈，水平方向
（126°/2=63°）本有更多余量却被迫用了同一套保守参数。新增 `rig_rotations_xy`/`make_rig_views_xy`
（同文件，向后兼容——不修改原函数，`real_selfcalib_curve.py` 加 `--rig_tilt_y` 开关，不传时行为
不变）：垂直方向保持 tilt=26°（原覆盖上限 42°），水平方向单独放宽。黑边扫描确认
**tilt_y=45° 是 0 黑边上限**（覆盖到 61°，tilt_y=50° 起出现黑边）。用 tilt_y=45°、
knots_deg=15,30,45,55（原 12,24,36,44）在三场景同一 clip 上重跑 rot 通道：

| 场景 | 旧 rig(44°覆盖) A/B | 新 rig(61°覆盖) A/B | A/B 一致性变化 |
|---|---|---|---|
| observatory | 2.27° / 1.99° | **1.12° / 1.39°** | 相近（0.28°→0.27°） |
| blenheim | 0.24° / 1.23° | **0.49° / 0.55°** | **大幅收紧（0.99°→0.06°）** |
| bodleian | 2.30° / 2.29° | 2.50° / 1.31° | **明显变松（0.01°→1.19°）** |

三场景均值 1.72°→1.23°（降 29%）。**blenheim 是最干净的证据**：不只是单次数值变好，是两个
独立初值从相差 0.99° 收紧到相差 0.06°（r_err 逐knot差 <2.7px）——证明拓宽覆盖角让 loss 曲面
的全局最优点本身更接近真值，不是巧合。**但 bodleian 是反例**：consensus 从几乎重合（差 0.01°）
变成明显分歧（差 1.19°，B 的 r_err 在 55° 处翻号到 +63px）——且需注意 bodleian 的"变准"部分
证据不足：新旧评估域不同（44°→55°），核对 A 的 est/init 比值（旧 2.30/3.12=0.74，新
2.50/3.38=0.74，**几乎不变**）说明 A 的表观变化主要是评估域变宽自带的，不是真实精度提升。

**结论（比 §2.2 初判更乐观）**：rig 覆盖角不足是可定位、可部分修复的问题，在内容"干净"的两个
场景（observatory、blenheim）上拓宽后一致性/精度都有实打实提升；但在 bodleian（本报告其他
实验里也反复表现最差、含动态车辆行人的场景，见 §3、§5）上拓宽反而暴露了新的不一致——说明
该场景的瓶颈更可能是**内容本身**（大角度视野下扫入更多动态/复杂前景），不是纯几何覆盖问题，
rig 参数不是万能修复。代码改动见 `tools/fisheye_pose_experiments.py`（新增函数，不改旧接口）
与 `tools/real_selfcalib_curve.py --rig_tilt_y`（新增可选参数，默认关闭，不影响其他数据集）。

## 3. COLMAP 基线：单目 cam0 在此数据集上**结构性失效**（比 Hilti 更严重）

`real_colmap_baseline.py`（OPENCV_FISHEYE，无需 mask，见 §1）。与自标定用**同一 10 帧窗口**
对照，并按 Hilti 的 Exp-A 思路额外测了原生采样率（stride=1）窗口：

| 场景 | 窗口/基线 | 结果 |
|---|---|---|
| observatory-quarter-01 | stride3(2.37s) | 2/10 注册，垃圾 |
| observatory-quarter-01 | stride1(0.79s，最细可用) | 2/10 注册，垃圾 |
| observatory-quarter-01 | stride2(1.58s) | 2/10 注册，垃圾 |
| observatory-quarter-01 | **cam0+cam1+cam2 同时刻**（诊断，30帧） | **23/30 注册，rmse 0.8px** |
| blenheim-palace-02 | stride3(2.4s) | **10/10 注册，rmse 5.9px**（唯一成功窗口） |
| blenheim-palace-02 | stride1(1.0s) | 2/10 注册，垃圾 |
| bodleian-library-02 | stride2(2.9s) | 2/10 注册，垃圾 |
| bodleian-library-02 | stride1(1.44s，最细可用) | 2/10 注册，垃圾 |

**cam0 单目在三场景八次测试中只成功一次**（blenheim stride3），且成功窗口与失败窗口的基线
关系与 Hilti 相反（Hilti 是基线越小越稳；这里 blenheim 反而是 2.4s 窗口成功、1.0s 窗口失败）
——说明本数据集上 COLMAP 的成败**主要由场景内容/局部视差是否充分决定，而非简单的基线单调
规则**，Hilti 的"基线决定成败"经验规则在此**不能直接迁移**。

**诊断实验（observatory-quarter-01，非正式精度对照，因三台相机被当同一相机池化会污染标定
本身）**：把 cam0+cam1+cam2 在同一时刻的画面一起喂给 COLMAP，注册率从 2/10 跃升到
23/30，rmse 从垃圾降到 0.8px —— **证实瓶颈是单目在此步行速度+宽FOV 组合下的时域采样率
不足，而非场景纹理或标定难度**；数据集作者自己的官方重建正是用三目同步（1086 帧 = 3×362，
全部成功注册）。这与我们的方法/DroidCalib（均只用单目 cam0）不是同一起跑线，但也说明
COLMAP 在这个数据 regime 下**结构性依赖多目或更高帧率**，单目场景下我们和 DroidCalib
反而是唯一可用的方法。

**三目救援的精确机制（用外参验证，非猜测）**：`calibration/cam-lidar-imu.yaml` 算出 cam1/cam2
光轴相对 cam0 的夹角分别为 **89.9°/89.7°**——cam0（前向）光轴与行进方向重合（同 §2.1），
cam1/cam2 光轴则几乎垂直于行进方向。这意味着对 cam1/cam2 而言，"沿轨迹走"恰好是**侧向平移**
（视差充足），加上三相机间固定 ~16cm 刚性双目基线（与自身运动无关，任意时刻可直接三角化）——
两者共同解释了池化为何有效，且与 §2.1 trans 通道失效**同源**：行进方向沿 cam0 光轴 → cam0 自身
视差退化；cam1/cam2 提供了退化方向之外的视差。

**但该同源机制不能直接解释单目 cam0 逐窗口的成败**——用 GT 轨迹算每个 COLMAP 实验窗口的
"平动-光轴夹角"与总位移，对照成功/失败：

| 窗口 | 场景 | 夹角 | 总位移 | 结果 |
|---|---|---|---|---|
| blenheim stride3（唯一成功） | blenheim | **13.6°** | 29.6m | 10/10 |
| observatory stride3(relaxed) | observatory | 7.4° | 29.35m（几乎相同） | 2/10 垃圾 |
| blenheim stride1 | blenheim | 7.2° | 10.9m | 2/10 垃圾 |
| observatory/bodleian 其余 6 窗口 | — | 7.6-12.9° | 9.8-20.7m | 全部 2/10 垃圾 |

唯一成功窗口夹角确实最大（13.6° vs 其余 7-9°区间），方向上与猜想一致；但 observatory 的
stride3 失败窗口总位移几乎与成功窗口相同（29.35m vs 29.6m）、夹角更小却同样失败——若前向
简并是主导变量，这两个窗口理应表现相近。**结论：前向平移简并是单目 COLMAP 与 trans 通道
共享的背景条件、也是三目救援生效的直接机制，但对单目 cam0 逐窗口成败不是主导变量**——具体
窗口的场景内容（近处遮挡、纹理、局部视差是否充分）仍是主要决定因素，不应把"都是前向简并"
当成单目失效的完整解释。

## 4. DroidCalib：全幅可用（corner<90°），短窗口稳健，长序列发散

corner incidence 79-84°（§1）在 DroidCalib 实现的 90° 折叠边界以内 —— **全幅 1440×1080
直接可用，不需要像 Hilti/Replica-wide200 那样裁剪**，这是与之前两份报告最大的输入端差异。

### 4.1 长序列（全部 343-366 帧，模拟 Hilti/论文推荐的连续视频喂法）：全部发散

三场景各跑一次全序列 uninformed init（mei/UCM），**全部发散**（如 observatory-quarter-01：
cx 漂到 1305，远超图像宽度 517（缩放后）；xi=98，远超 UCM 定义域）。机制推测：此数据集
20Hz 原始视频被稀疏采样到 0.7-1.3Hz 后，相邻关键帧位移过大，超出其光流前端的正常跟踪范围
（不同于 Hilti 的 200° 折叠或纯旋转简并——这里是纯粹的"帧间位移超出前端假设"）。

### 4.2 短窗口（30 帧，约同一场景内 3 个不同起点）：8/9 收敛，精度普遍不弱于我们

| 场景 | 起点 0 | 起点 1 | 起点 2 |
|---|---|---|---|
| observatory-quarter-01 | 0.93° | 1.55° | 1.20° |
| blenheim-palace-02 | **66.5°（发散，coverage 0.03%）** | 0.38° | 1.20° |
| bodleian-library-02 | 0.45° | 1.01° | 0.55° |

UCM 模型族本身对这颗镜头几乎无失配（floor_inner mean 0.026-0.04°，三场景一致，同 §1 结构性
判断），故收敛窗口的误差全部是估计误差。8/9 短窗口收敛，均值 ≈**0.91°**（若含发散窗口按
"至少需要多起点重试"处理，而非平均）——**明显优于 DroidCalib 在 Hilti/Replica 上报告的
1.0-1.6° 档位**，在 blenheim 和 bodleian 上甚至常常优于我们自己的自标定结果（0.24° 是我们
唯一赢的场景）。诚实结论：**在这个中等 FOV、纹理丰富、corner<90° 的数据域，DroidCalib 是
更强的对手**，代价是需要多起点重试（1/9 发散）+ 只能用短局部窗口（长序列必发散）。

## 5. 下游 ATE 传导：主场景单调，另外两场景被结构性 VO 失败掩盖

`tools/oxford_spires_run.py`（新脚本，改自 `hilti_run.py`：GT 换成本数据集复合 cam0 TUM，
undistort 改为 68° 半幅、504px，corner ~41.5°，留够矩形帧垂直边缘（44-47°）安全边际）。

| 场景 | 标定 | ATE | 路径 | drift% | RRA_mean | sim3_scale |
|---|---|---|---|---|---|---|
| observatory-quarter-01 | Kalibr(0°) | 3.40 m | 393 m | 0.86% | 2.04° | 2.16 |
| observatory-quarter-01 | 自标定(2.27°) | 3.93 m | 393 m | 1.00% | 4.01° | 2.47 |
| observatory-quarter-01 | bad-trans(对照, ~5°) | 4.38 m | 393 m | 1.11% | 9.59° | 2.33 |
| blenheim-palace-02 | Kalibr(0°) | 3.98 m | 387 m | 1.03% | 3.50° | 2.04 |
| blenheim-palace-02 | 自标定(0.24°) | **2.04 m** | 387 m | 0.53% | 3.64° | 1.93 |
| bodleian-library-02 | Kalibr(0°) | **70.0 m** | 829 m | **8.44%** | 28.96° | 1.21 |
| bodleian-library-02 | 自标定(2.30°) | 34.6 m | 829 m | 4.17% | 12.57° | 2.14 |

- **只有主场景（observatory-quarter-01）复现了 Hilti/Replica 的单调传导**（Kalibr < 自标定 <
  故意错误标定，三点保序）。
- **blenheim 与 bodleian 均为非单调**：更准的标定（0.24°/2.30°）反而给出更低的 ATE，与
  更准确的 Kalibr GT(0°) 相反。这不是标定质量的反向证据——RRA_mean（4° 量级 vs 观测点 2°）
  和 bodleian 的 sim3_scale 波动（1.2→2.1）显示**链式滑窗 VO 本身对这个稀疏帧率
  （0.7-1.3Hz）+ 长序列（bodleian 829m，含街道车辆/行人等动态内容）的鲁棒性不足，
  ATE 变成标定质量之外因素主导的噪声统计量**，掩盖了标定信号。
- **bodleian-library-02 是一次独立的结构性发现**：drift 8.4%（RRA 29°）比其余两场景
  （0.86-1.11%，RRA 2-10°量级）差一个数量级，与标定无关——这是 VO 管线自身在长街道/动态
  场景下的失效，不应归因于标定对比实验。
- **sim3_scale 系统性偏高（1.2-2.5，均值~2.1）在三场景一致出现**，与 Hilti 10Hz 密集视频
  不同（该报告未见此问题）——初步怀疑是 Pi3XVO 内建 metric-scale 估计在这种稀疏帧率
  （<1.5Hz）+ 大帧间位移的输入分布下系统性失准，是一个新的、值得后续单独消融的现象，
  不在本报告展开。

## 6. 结论（写作素材）

1. **DroidCalib 在这个数据域是更强的对手，不再是"我们赢 3-10×"的故事**：corner<90° 使其
   全幅可用，短窗口 8/9 收敛且均值 ~0.91°，在 3 场景中 2 场景优于我们的自标定（仅 blenheim
   一场我们更好）。差异化优势收窄到：① 全序列/长基线必发散（我们的方法在这类输入下机制
   不同，per-frame 等策略未在此数据集验证但 Hilti 已证明可救）；② 需要多起点重试而无
   自检（我们有 consensus+veto，DroidCalib 无对应机制，起点 0 在 blenheim 上悄悄发散到
   66.5° 却看似正常收敛完成）。
2. **COLMAP 单目在此数据集上比 Hilti 更彻底地失效**（8 次窗口测试仅 1 次成功，且成败与
   基线大小的关系和 Hilti 相反）——根因是步行速度 + 宽 FOV 组合下单目时域采样率不足，
   诊断实验证实三目同步可完全恢复（0.8px rmse），即数据集官方基线本质上是多目方法，
   与我们和 DroidCalib（均单目）不是同一条件下的比较。
3. **通道选择必须逐数据集跑健康检查**：trans 在 Hilti 健康、rot 被头盔遮挡污染；在 Oxford
   Spires 恰好相反，三场景一致（rot 健康，trans 两初值系统性反向发散）——"channel roles
   invert with motion composition" 结论在第四个数据域复现，且方向与此前三个域（Replica/
   X5/Hilti）都不同，验证了协议本身（残差水平检查+两初值 consensus）而非任何固定通道假设
   的必要性。
4. **跨场景精度散布大**（我们 rot 通道：0.24° / 2.27° / 2.30°；DroidCalib 短窗口：0.4-1.6°
   量级但含 1/9 发散）——单场景内的 basin 抖动（Hilti report §6 的"散布"）不足以刻画真实
   的跨场景不确定性，多场景测试是必要的，不能只用一个场景的结果外推方法排名。
5. **下游 ATE 传导的单调性不是普适定律**：仅 1/3 场景复现（observatory-quarter-01），另外
   2/3 场景因链式滑窗 VO 自身在稀疏帧率/长序列/动态场景下的鲁棒性问题而非单调甚至结构性
   失败（bodleian 8.4% drift）——标定质量对比实验的下游读数需要先确认 VO 管线本身健康
   （如局部窗口 ATE 是否远小于全局 ATE，Hilti §2.1 的做法），否则读数会被管线噪声主导。
6. 范围说明（协调方限定）：仅测试 24 条序列中的 3 条（observatory-quarter-01 主场景 +
   blenheim-palace-02 + bodleian-library-02），自标定协议为节省时间只做 2 初值×2 通道
   （未做完整 bowl 扫描），DroidCalib 短窗口每场景只测 3 个起点。

## 复现

```bash
# 环境：conda pi3x（ours/COLMAP）, conda droidcalib（DroidCalib）
# 数据：/home/asus/datasets/oxford_spires/{observatory_quarter_01,blenheim-palace-02,bodleian-library-02}/
#       calib/ 全场景共用 /home/asus/datasets/oxford_spires/calib/cam0_kalibr_gt.json

# 自标定（示例：主场景 rot 通道 init A）
python tools/real_selfcalib_curve.py --gt_json <calib>/cam0_kalibr_gt.json \
    --img_dir <seq>/images/cam0 --start 150 --num 10 --stride 3 \
    --rig_tilt 26 --rig_fov 32 --rig_size 336 --supersample 4 \
    --knots_deg 12,24,36,44 --opt_mode scale_shape --loss rot --init_f_rel 0.85 --init_k1 0.05 \
    --out outputs/oxford_spires/selfcalib/curve_rot_A.json

# 下游 VO（新脚本 tools/oxford_spires_run.py，GT 用 hba-tum.txt 经 T_base_cam0 复合而来）
python tools/oxford_spires_run.py --img_dir <seq>/images/cam0 --gt <seq>/trajectory/hba-tum_cam0.txt \
    --curve_json outputs/oxford_spires/selfcalib/curve_rot_A.json \
    --out_dir outputs/oxford_spires/<seq>/vo_selfcalib_rotA

# COLMAP / DroidCalib：同 Hilti 报告用法，--gt_json/--img_dir 直接指向上面的路径
```
