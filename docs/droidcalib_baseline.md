# DroidCalib 竞对基线：Replica 仿真 + Insta360 真实数据

日期：2026-08-16 · 环境：conda `droidcalib`（torch 2.5.1+cu124，RTX 4090/sm_89）· 分支 `fisheye-stage1`

DroidCalib（Hagemann et al., ICCV 2023, Bosch）= DROID-SLAM + 自标定 BA，从单目视频估计内参。
相机模型：pinhole / focal / **mei（UCM：fx, fy, cx, cy, ξ，无径向多项式）**。代码在 `DroidCalib/`，
权重 `droidcalib.pth`。我们的入口：`tools/droidcalib_run.py`（跑）+ `tools/droidcalib_eval.py`（评估，
ray-angle 指标与我们自标定报告同口径）。结果在 `outputs/droidcalib/`（每个 run 一个目录，
`result.npz` + `summary.json` + `eval.json`）。

## 1. 移植与补丁（重要：原版在我们所有序列上直接崩溃）

官方环境（torch 1.10 + cudatoolkit 11.3）不支持 4090。移植到 torch 2.5.1+cu124 一次编译通过
（nvcc 12.4 来自 GIFStream env，`CUDA_HOME=~/miniconda3/envs/GIFStream`）。对 `DroidCalib/` 打了
4 个补丁（`git diff` 可见，均为最小修改）：

1. `setup.py`：gencode 只留 sm_89。
2. **NaN 保护（`src/droid_kernels.cu` ×2 处 + `droid_slam/geom/projective_ops.py` ×2 处）**：
   UCM 反投影 `sqrt(1+(1−ξ²)r̂)` 在 ξ>1 且像素靠边时对负数开根 → NaN 注入 BA →
   `Exception: nan values in depth`。未打补丁时 **Replica 与真实数据、任何 init 全部崩溃**——
   因为我们镜头的最优 ξ≈1.2–2.0（见 §2），正常收敛路径必然进入 ξ>1 区。补丁 = clamp sqrt
   参数 + 把 `beta−ξ`、`z+ξr` 除数限制在远离 0（保号），域内行为不变。
3. `droid_slam/motion_filter.py`：入库时整个 5 维内参向量除以 8（特征分辨率），ξ 是无量纲量也
   被除 → informed-ξ init 实际变成 ξ/8、fixed-intrinsics 模式跑的是错误 ξ。改为只除前 4 维。
   （上游 `demo.py` 的 `intrinsics[0::2] *= sf` 对 5 维向量同样会错误缩放 ξ，init ξ=0 时无害；
   我们的 runner 已改为 `[0:4:2]`。）
4. **实现级限制（未修，作为方法边界报告）**：反投影把点归一化到 z=1 平面
   （`X=(βx/(β−ξ), βy/(β−ξ), 1)`），θ>90° 的光线被折叠到前半球。UCM 模型本身（ξ≥1）可以表示
   θ>90°，但该实现不行 ⇒ 视场超过 90° 的内容是结构性障碍。

### 1.1 论文自身的评测包络（为什么这些问题他们没遇到）

其 `evaluation_scripts/config.yaml` 显示论文只在三个**窄视场**数据集上评测：TartanAir 16 条
（零畸变针孔，角点 θ=51.3°）、TUM-RGBD fr1 9 条（radtan，角点 37.7°）、EuRoC 11 条
（radtan，角点 44.2°）；mei/UCM 模型**只在 EuRoC**（44°）上跑过，其余实验全是
pinhole + 预去畸变图；ablation = init 内参扰动 ±5–25%（×3 seeds）对 ATE 的影响。
⇒ 最优 ξ 全 <1、内容离 90° 差 40°、图像无无效区、运动都有充分平移——我们踩到的四个失败
（ξ>1 NaN、θ>90° 折叠、黑角发散、纯旋转简并）全部位于其评测包络之外，属于首次暴露。
（其论文指标是像素域 mapping error，与我们的 ray-angle 指标不同口径，故本报告统一重算。）

## 2. 评估口径 + UCM 模型族下限

- DroidCalib用的是UCM相机模型，相对于 Replica的DS相机模型是出族的， 这里看一下因为相机模型出族引起的误差又多少： 总误差 = 估计误差（数据、优化、实现造成） + 模型族失配（它的相机模型压根表示不了真实镜头）

指标 = 与真值模型的光线夹角（像素网格均值），inner（θ≤64°）/ full（到 θ_max 或角点），
与 stage-2 报告一致。先回答"UCM 族能不能表示我们的镜头"（类比 COLMAP 的
OPENCV_FISHEYE 0.4° 天花板）——**能，几乎无失配**：

| 真值镜头 | best-fit UCM (f, ξ) | 残差 inner / full |
|---|---|---|
| Replica room0 DS(190.4, ξ=−0.209, α=0.594)，角点 89.2° | 709.4, 1.961 | 0.019° / 0.047° |
| Replica wide200 DS(160, 0.3, 0.57)，角点 128° | 269.0, 1.215 | 0.008° / 0.188°(128°) |
| 真实等距 f=514.37，盘 θ≤89° | 1387.2, 1.728 | 0.022° / 0.136° |

⇒ DroidCalib 没有 COLMAP 那样的模型族天花板，下面的误差全是**估计误差**。
（注意最优 ξ 全部 >1 —— 这就是为什么原版必然踩 NaN。）

## 3. 结果

协议：视频喂法按其 README 推荐（~300 连续帧、stride 2、内部缩放到 ~440²）；uninformed init =
其默认 f=(w+h)/2、主点=图心、ξ=0；informed init = 上表的 best-fit UCM。每次运行 10–40 s（含 12 轮
全局 BA），比我们的 NM 优化（~5 min）快一个数量级、与 COLMAP（4 s）同档。

### 3.1 Replica 仿真（帧 0–598 stride 2 = 300 帧，有 GT 位姿）

| 运行 | init | inner° | ate/extent | rot° | 备注 |
|---|---|---|---|---|---|
| room0（角点 89.2°，域内）×2 | uninformed | **1.43 / 1.07** | 0.0020 / 0.0023 | 0.40 / 0.15 | 收敛一致：f≈726(+2.3%), ξ≈1.98 |
| room0 | UCM init | 1.04 | 0.0023 | 0.18 | 与 uninformed 同解 |
| room0（内参冻结在 GT-fit UCM） | — | (0.03 输入) | 0.0061 | 0.54 | 纯位姿参考 |
| wide200 全幅（角点 128°） | 两种 init 都试 | **发散**（fy<0 / ξ=18…) | 0.41–0.52 | 114–117 | θ>90° 折叠区 = r>221px |
| wide200（内参冻结 GT-fit UCM） | — | — | 0.0141 | 0.80 | 位姿勉强，标定不可能 |
| wide200 裁到 θ≤90°（312²）×2 | uninformed | **1.17 / 1.59** | 0.0025 / 0.0019 | 0.17 / 0.38 | f≈282(+4.9%), ξ≈1.3 |
| wide200 裁 312² | UCM init | 发散 | — | — | 见 §4 现象 3 |

同场景参照（我们的方法：r(θ) scale+shape，t30/f55 border-free rig，**全幅原图**、仅 10 帧
（0–1000 stride 100），多 init 取最低残差；COLMAP：OPENCV_FISHEYE + in-basin init）：

| 方法 | 场景/输入 | inner° | 备注 |
|---|---|---|---|
| ours init A / B | room0 全幅（角点 89.2°） | **0.248** / 0.119 | 与 DroidCalib 同场景；两 init 曲线互相吻合（共识通过），择低残差选 A（trans 0.0363 vs 0.0368，均已低于 GT floor 0.0388 = 噪声区打平） |
| ours init A / B | wide200 **全幅**（角点 128°，DroidCalib 无法处理的输入） | **0.100** / 0.944 | 择低残差规则选 A |
| COLMAP | wide200 全幅 + mask | ~0.4 | OPENCV_FISHEYE-vs-DS 模型族天花板 |

### 3.2 真实数据（Insta360，等距 f=514.37，无 GT 位姿 → 只评内参）

| 运行 | init | inner° | 备注 |
|---|---|---|---|
| 全幅 1600²（黑角，盘外无效区）clip0 | uninformed | 发散（fy=−381, cx 漂 624px） | |
| 全幅 1600² clip0 | UCM init | 发散（ξ=27.8） | **无 mask 支持是硬伤** |
| c1130 裁掉黑角（内容仍到 89°）×2 | uninformed | **1.49 / 1.42** | f≈1490(+7%), ξ≈1.9 |
| c1130 | UCM init ×2 | 发散 ×2 | θ→90° 奇点上初始化，float32 BA 崩 |
| c810（纯内场 θ≤64°） | uninformed | 2.52 | f≈1368, ξ≈1.66（接近 GT-fit！但角度误差大：中心/形状小偏差在窄场放大） |
| c810 | UCM init | **1.08** | 窄场时 informed init 反而稳 |
| 纯旋转段（5395–5515，43° rot，COLMAP 静默失败段） | 两种 init | **7.1 / 18.1** | 默认参数仅收 7 个关键帧（<warmup=8）；主点漂 68–120px |
| 纯旋转段，放宽关键帧救援（filter_thresh 2.4→1.0/0.5，warmup 8→4，kf_thresh 4→2） | uninformed | 32.6 / 65 / 90 / 180 | **救援失败且更糟**：关键帧 7→10/14/28，误差反而爆炸。失败根因不是关键帧饥饿，而是纯旋转下逐像素深度不可观测 → 其 depth 参数化的自标定 BA 几何简并（与 COLMAP 低 N"可调参救"的初始化门槛问题性质不同） |

同数据参照（ours：**全幅 1600² 原图直接用**，无需裁剪，clip0 仅 10 帧 stride 60）：

| 方法 | clip0 | 纯旋转段 | 备注 |
|---|---|---|---|
| ours（r(θ) scale+shape / rot 通道） | **0.34** / 0.70（init A/B） | **0.161–0.209**（多 init 互差 0.063°） | 纯旋转段用 rot 通道（§4.2f 协议） |
| COLMAP（in-basin init + mask） | **0.090–0.118** | 2.7–3.1（**静默**失败：9/9 注册、无警告） | bare init 崩溃（2/10 注册） |

### 3.3 三方法对比（同一数据、同口径 inner ≤64°）

| | 真实 clip0 | 真实纯旋转段 | 仿真 | 耗时 | 输入要求 |
|---|---|---|---|---|---|
| **ours（r(θ) scale+shape）** | **0.34°** | **0.16–0.21°** | 0.10°（wide200 全幅）/ 0.12–0.25°（room0，与 DroidCalib 同场景） | ~5 min | 原图直接用；10 帧即可；2 帧也能 0.2–0.8° |
| COLMAP（in-basin init） | **0.09°** | 2.7–3.1°（静默失败） | ~0.4°（模型族天花板） | 4 s | 要 mask + in-basin init；N≤2 结构性失败 |
| DroidCalib | 1.1–1.5°（**且必须先裁掉无效区**，原图发散） | 7–18° | 1.0–1.6°（room0/裁剪 wide200；**128° 全幅无法处理**） | 10–40 s | 无 mask；内容须 θ<90°；须连续视频（300 帧）；informed init 反而危险 |

按 `real_calib_impact.md` §5 的下游换算（inner 误差 ~1° ⇒ acc@5cm 掉到 ~40%），DroidCalib 的
1.1–1.5° 档标定属于"下游有可见代价"区间；其位姿（SLAM 主业）在域内数据上很强
（ate/extent ~0.002，rot 0.2–0.4°，与自标定同时完成）。

## 4. 结论（写作素材）

1. **视场边界**：DroidCalib 的 mei 实现折叠 θ>90° 光线 → ≥90° FOV 的鱼眼（我们的 178° 镜头、
   128° wide200 渲染）结构性失败；必须裁剪到 <90° 才能工作。我们的方法直接吃全幅。
2. **无效区敏感**：没有 mask 机制，圆形鱼眼的黑角就足以让它发散（裁掉即恢复）。
3. **init 悖论（可复现 ×2）**：从 GT-family best-fit UCM（ξ≈1.7）初始化反而发散——初始即把近 90°
   像素放在 z=1 折叠奇点上；其自标定路径依赖"从 ξ=0 爬升"。⇒ 不能用"给更好 init"来救它，
   这与 COLMAP（in-basin init 即 0.09°）形成对照。
4. **精度档位**：在它能工作的输入上（域内 + 无黑角 + 运动充分），稳定收敛到 **1.0–1.6°**
   （run-to-run 散布 ±0.3°），比 ours（0.10–0.34°）差 3–10×，比 in-basin COLMAP 差一个数量级；
   模型族下限（0.02°）说明这是估计/实现瓶颈，不是 UCM 表示力瓶颈。
5. **纯旋转段**：7–18°，比 COLMAP 的静默失败更差；放宽关键帧（更多帧、更低 warmup）的救援
   尝试全部更糟（32–180°）——失败是深度参数化 BA 在无视差下的结构性简并，不是关键帧数量
   问题。⇒ "parallax-free" 生态位里我们仍是唯一可用的方法（rot 通道 0.16–0.21°，
   因为 rot 通道不经过深度/三角化，直接比较旋转）。
6. 公平性说明：给了它推荐食谱（300 连续帧；ours 只用 10 帧）；NaN 补丁只加数值保护不改语义；
   所有失败结论都在 informed init 下复核过。

## 复现

```bash
# 环境：conda droidcalib；编译见 §1（CUDA_HOME 指向带 nvcc 12.4 的 env）
PY=~/miniconda3/envs/droidcalib/bin/python
$PY tools/droidcalib_run.py --imagedir data/replica_fisheye/room0/results \
    --pattern 'frame*.jpg' --start 0 --stride 2 --num 300 --out outputs/droidcalib/room0_uninformed
# 评估（pi3x env）：
python tools/droidcalib_eval.py --result outputs/droidcalib/room0_uninformed \
    --gt_json data/replica_fisheye/room0/intrinsics_ds.json --traj_gt data/replica_fisheye/room0/traj.txt
# 裁剪数据集：python tools/droidcalib_prep_crops.py（输出 outputs/droidcalib/crops/ + GT json）
```
