# AnyCalib 竞对基线：单帧学习法在四个镜头域上的表现

日期：2026-08-24 · 环境：conda `pi3x`（torch 2.5.1+cu124，RTX 4090）· 分支 `fisheye-stage1`

AnyCalib（Tirado-Garín & Civera, arXiv 2503.12701）= 单帧学习法标定：DINOv2-L 骨干回归全图稠密
ray/FoV field，再对任选相机模型（kb:4 / eucm / division 等 12 族）做线性拟合 + Gauss-Newton 精化。
**每次预测只看 1 张照片**——与我们 / COLMAP / DroidCalib 的多帧几何法是本质不同的方法类别。
代码 `/home/asus/Research/AnyCalib`（editable 装入 pi3x env，仅依赖 torch），权重 1.19 GB/个
（`anycalib_gen` + `anycalib_dist` 已下载至 `~/.cache/torch/hub/anycalib/`）。
我们的入口：`tools/anycalib_baseline.py`；结果 `outputs/anycalib/*.json`。

## 1. 评估口径

- 指标与 DroidCalib 报告完全同口径：`tools/droidcalib_eval.ray_angle_deg`（与真值模型的光线夹角，
  像素网格均值），inner（θ≤64°）/ full（到 θ_max 或角点）。
- 像素约定转换：AnyCalib 用 corner-origin（像素中心 = index+0.5），我们的工具用 index-origin，
  适配器在接口处做 ±0.5 平移（1600² 图上 0.5 px ≈ 0.06% f，但保持严格正确）。
- **帧数与聚合定义**：每个数据集取 10 帧（与我们自标定同一批帧），逐帧独立预测。报告两级：
  **单帧**（10 个独立结果的 median 与 spread）与 **10×1 帧中位聚合**（对参数向量逐元素取中位
  ——网络从未联合看多帧，这只是最朴素的后处理）。
- 相机模型选 `kb:4`（Kannala-Brandt 4 系数，= OpenCV fisheye 约定）。**族下限 ≈ 0，误差全是
  估计误差**：真实 X5（精确等距）与 Oxford（Kalibr KB4）真值本身就在 KB 族内；DS 真值用
  AnyCalib 自己的拟合器验证 kb:4 族 floor：room0 0.000°/0.000°，wide200 0.000°/0.003°
  （inner/full）。这点与 DroidCalib（UCM 族 floor 也≈0）一致，与 COLMAP 在 DS 上的
  ~0.4° OPENCV_FISHEYE 天花板不同。
- 帧选择：real clip0 帧 0–540 stride 60；Replica frame* stride 60 取 10 帧；Oxford stride 36
  覆盖整段（366 帧 @~1.4 Hz）。耗时 ~0.05 s/帧（不含首帧 warmup）。

## 2. 结果总表（anycalib_gen + kb:4，单位 °；末列为我们的方法作对照，完整四方法对比见 §3）

| 镜头域 | 单帧 median [min..max] inner | 10帧中位聚合 inner / full | fx 单帧散布 | Ours inner（10帧联合） |
|---|---|---|---|---|
| 真实 X5（精确等距 178°，黑角） | 0.84 [0.44..1.93] | **0.29 / 0.37** | 465–518（GT 514.4，±5%） | 0.34（full 0.74） |
| Replica room0（DS，角点 ~89°） | 1.07 [0.36..2.05] | 0.82 / 0.77 | 218–253 | **0.12–0.25** |
| Replica wide200（DS，角点 128°） | 2.14 [0.98..3.35] | 2.20 / **7.11** | 117–131 | **0.10** |
| Oxford observatory（真实 KB 126°） | 2.60 [1.82..4.57] | 2.38 / 2.33 | 577–701（GT 698.2） | **1.12/1.39** |
| Oxford blenheim | 2.60 [1.96..4.68] | 2.90 / 2.84 | 603–726 | **0.49/0.55** |
| Oxford bodleian | 4.52 [1.87..7.40] | 4.37 / 4.23 | 531–682 | **2.50/1.31** |

### 2.1 真实 X5：与我们同档，且 full-disk 更好

10 帧中位聚合 0.29°（inner）与我们的 0.34° 同档；**full-disk 0.37° 好于我们的 0.74°**——
66–89° 环带对它是单帧内的真实观测，而我们的曲线在 >64° 只能线性外推（rig loss 刻意不用
70–89° 内容，否则引入 +5–10% 焦距偏差；外环带专属标定实验也是负面结论）。
中位参数 fx=498（−3.2%）被 +k1=0.088 补偿，r(θ) knot 误差 [16/32/48/64°] =
[−3.8, −3.7, −1.0, +0.1] px——"比曲线不比参数"的结论对它同样成立。

变体消融：
- **黑角不是问题**：valid-disk masked 重拟合（erode 0.97）inner 0.26° ≈ off-the-shelf 0.29°，
  没有增益；masked 的 full 反而退化到 0.77°（把盘边缘 ~86–89° 的约束也裁掉了，rim 变成外推）。
  直接全图喂即可。
- **`anycalib_dist` 权重更差**（inner 1.22° vs 0.29°），`gen` 是正确选择。

### 2.2 Replica：FOV 越宽退化越快

- room0（角点 ~89°）：聚合 0.82°——比我们（0.12–0.25°）差 3–7×，与 DroidCalib（1.07/1.43°）同档偏好。
- wide200（角点 128°）：inner 2.20°，**full 7.11°**。knot 误差 [20/40/60/80°] =
  [+0.7, +4.0, +11.5, +24.1] px——内场尚可、高角度区系统性外扩，full-disk 误差由 >80° 区主导。
  它至少全幅返回数字（DroidCalib 全幅直接发散、必须裁剪到 <90°），但精度已不可用。

### 2.3 Oxford Spires：系统性偏差，聚合救不回来

三场景聚合 2.38 / 2.90 / 4.37°，且 **10 帧中位 ≈ 单帧 median ⇒ 是 bias 不是 scatter**，
加帧数不会收敛。焦距全部系统性低估（中位 fx 646/643/588 vs GT 698，−7.5%/−7.9%/−15.8%），
knot r 误差全为负（−13..−55 px，曲线整体偏小）。真实 Alphasense 镜头 + 街景/建筑内容
显然在其训练分布之外。最差的 bodleian 恰好也是我们和 COLMAP 的最差场景（动态街道），
但对单帧方法而言动态物体本身不构成解释——更可能是场景内容（大面积建筑立面/天空）本身难。

## 3. 与我们 / COLMAP / DroidCalib 的对比（inner θ≤64°，含帧数）

真实 X5 clip0（同一段视频）：

| 方法 | 输入帧数 | inner | full ≤89° | 耗时 | 前提条件 |
|---|---|---|---|---|---|
| AnyCalib 单帧 | **1** | 0.84（median） | 1.53 | 0.05 s | 无 |
| AnyCalib 中位聚合 | **10 × 1 帧独立** | 0.29 | **0.37** | ~1 s | 无 |
| Ours（曲线自标定） | **10 帧联合** | 0.34 | 0.74（>64° 外推） | ~5 min | 运动 gate（ratio≲2, 视差≳0.01） |
| COLMAP（in-basin） | **10 帧** | **0.09** | — | 4 s | 初值 basin + 特征 + 视差 |
| DroidCalib | **300 帧视频**（内部 13 关键帧） | 1.08–1.5 | — | ~30 s | 须裁剪至 <90°，无黑角 |

跨数据集（各方法帧数：AnyCalib 10×1；ours 10 联合；DroidCalib 300，Oxford 为 30 帧短窗口）：

| 数据集 | AnyCalib | Ours | DroidCalib | COLMAP |
|---|---|---|---|---|
| room0（DS ~89°） | 0.82 | **0.12–0.25** | 1.07–1.43 | — |
| wide200（DS 128°） | 2.20（full 7.11） | **0.10** | 1.17–1.59（须裁剪） | ~0.4 族天花板 |
| Oxford observatory | 2.38 | 1.12/1.39 | 0.93†（干净场景） | 8 窗口仅 1 成功 |
| Oxford blenheim | 2.90 | **0.49/0.55** | 0.38† | 同上 |
| Oxford bodleian（动态） | 4.37 | 2.50/1.31 | **0.67**（3 起点均值） | 同上 |

† 干净场景两数字含 1 次静默发散起点；Oxford 我们的评估域为 θ≤55°（拓宽 rig 后的 knot 范围），
AnyCalib 为 ≤64°——该镜头角点仅 ~84°，full≈inner，域差异对档位判断无影响。

## 4. 解读与定位

1. **AnyCalib 只在"教科书镜头"上达到我们的水平**。真实 X5 图像是 inverse-map 到精确
   r=fθ 的——恰是合成畸变训练分布的舒适区。换成 DS 仿真镜头、128° 超广角、或真实
   Oxford KB 镜头，退化到 0.8–4.4°，且 Oxford 上是系统性 bias。
2. **帧数维度是它的卖点也是天花板**：1 帧 0.05 s、无运动/特征/视差要求、黑角免疫
   ——但聚合只能消 scatter（X5 上 0.84→0.29°），消不了 bias（Oxford 上 4.4°→4.4°）。
   这是"单帧先验 vs 场景内几何优化"的本质差别，也是论文里区分两类方法的论据。
3. **full-disk 覆盖是它对我们的真实优势**（X5 上 0.37 vs 0.74°），应诚实报告；缓和因素是
   已验证的传导定律：下游重建代价基本只跟 inner-field（θ≲65°）误差挂钩，外环带误差
   对下游几乎不要钱——它的全盘覆盖在下游端兑现不成同比例收益。
4. **对我们最有用的角色是初值源**：单帧即得 ~±5% 焦距级别的先验，可直接替换我们的
   人工扰动初值、也能把 COLMAP 送进收敛 basin（其 bare init 在 3.7× GT 时全崩）。
   "AnyCalib init → 我们的曲线优化"组合实验的基础已就位。
   **竞对独立性原则**（2026-08-25 补）：任何用到 AnyCalib 输出的配方（初值居中、
   外场拼接）只能作为单独的"组合/互补"结果报告，不得计入 head-to-head 对比表里的
   "ours"行——自含版单帧对比见 `real_fisheye_fewframe_experiments.md` 实验 3e
   （ours 自含内场 0.29° vs AnyCalib 0.51°，全盘 1.26° vs 0.89°，各赢一半）。
5. 论文 baseline 表中它必须在场：X5 行如实写 0.29°（与我们平手、快几个量级），
   配合三组跨镜头崩溃数字说明为什么 scene-specific 自标定仍然必要。

## 5. 复现

```bash
# pi3x env；权重已缓存，脚本用法见 docstring
python tools/anycalib_baseline.py \
    --gt insta360:/home/asus/datasets/insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1 \
    --img_dir /home/asus/datasets/insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1/images \
    --num 10 --stride 60 --model_id anycalib_gen --cam_id kb:4 \
    --out outputs/anycalib/real_clip0_gen_kb4.json
# 变体：--masked_fit（valid-disk 内拟合）；--floor（kb:4 对 DS 真值的族下限）；
# Replica：--gt json:data/replica_fisheye/room0_wide200/intrinsics_ds.json --pattern 'frame*.jpg'
# Oxford：--gt kalibr_cam0 --stride 36 --knots_deg 15,30,45,55
```
