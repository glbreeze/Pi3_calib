---
title: "Camera-Tangent Protected GS：鱼眼内参与 Gaussian 场景共适应研究日志"
date: 2026-08-21
status: "research-design"
premise_status: "directional-evidence-only"
method_status: "specified-not-yet-validated"
target_venue: "ICRA"
---

# Camera-Tangent Protected GS：鱼眼内参与 Gaussian 场景共适应研究日志

> 当前状态：科学问题已经收窄，方法核已经定义；Oxford toy 给出了有价值的方向性现象，但预注册强判据未通过，且尚未完成 learnable-intrinsics 的因果实验。因此本文档中的“方法”是待实现、待证伪的研究设计，不是已经成立的论文结论。

## 0. 一页结论

### 0.1 我们真正要研究什么

我们不再问一个已经被回答过的宽问题：

> 能否在拟合 NeRF/3DGS 时一起优化鱼眼内参？

真正的问题是：

> **当鱼眼内参与高自由度 3D Gaussian 场景从同一 photometric loss 联合优化时，场景更新是否会复制本应由共享鱼眼内参解释的图像变化，使错误内参仍获得很好的渲染分数，却留下有偏的几何？如果会，能否只移除 GS 更新中的“相机切空间分量”，而保留其余场景学习能力？**

### 0.2 当前方法核

暂定名：**Camera-Tangent Protected Gaussian Splatting（CTP-GS）**。

方法包含两层解耦：

1. **相机内部解耦**：用已有的尺度–形状投影曲线参数化，降低 $f,k_1,k_2$ 之间的数值耦合。
2. **相机–场景解耦**：把共享鱼眼模型在图像空间产生的局部切空间，定义为 GS 场景更新的 exclusion subspace。每一步只从数百万维 GS 更新中移除至多 $d$ 个相机方向，其余更新不变。

LiDAR/TLS **点几何不进入主训练目标**，只用作隐藏的 metric-geometry 评价。外部 odometry 可以只提供位姿，但训练中没有 point-cloud、depth 或跨模态 alignment residual。第一版任务使用固定或强约束、且不依赖待估鱼眼内参的机器人位姿，以先隔离 $K\leftrightarrow G$ 耦合；否则 pose 也可能参与补偿。

### 0.3 最重要的证据边界

Oxford OQ01 fixed-$K$ toy 中，四个错误内参臂都得到比 oracle 更高的 held-out query PSNR，同时以各 arm 自身 rays 评价的 query TLS depth MAE 增加 $5.7\text{--}8.2\,\mathrm{cm}$。该单次 toy 只说明 **RGB 排序与 ray-conditioned TLS-depth consistency 排序相反**；因为 depth evaluator 本身也使用候选 $K$，它还不能单独证明地图几何已经变坏。

但该实验的正式状态仍是：

```text
NOT_SUPPORTED_IN_OQ01_TOPOLOGY_FROZEN_TOY
```

原因是预注册的强退化阈值（例如 depth error 至少 $2\times$）没有达到，而且 $K$ 在该实验中是固定的，并未证明联合优化会把 learnable $K$ 推向或留在错误值。

---

## 1. 研究范围与术语

### 1.1 第一篇论文的任务定义

输入：

- 同一台静态内参、中央投影鱼眼相机拍摄的原生视频 $\{I_v\}_{v=1}^N$；
- 固定或具有强独立先验的相机位姿 $\{T_v\}_{v=1}^N$，优先来自 LiDAR odometry、wheel–IMU、motion capture 或经过严格控制的 GT，而不是依赖同一未知鱼眼内参的视觉前端；
- 一个单调的初始中央鱼眼投影曲线 $r_0(\theta)$；
- 一个待优化的静态 3D Gaussian 场景 $G$。

训练时不使用：

- 棋盘格或 AprilTag；
- 线段、消失点、SIFT/SuperPoint 等显式图像 feature；
- learned depth、flow 或 correspondence network；
- LiDAR/TLS 几何 loss。

输出：

- 一条跨帧、可冻结并跨场景复用的中央鱼眼 ray curve $\hat r(\theta)$；
- 每个场景对应的 3D Gaussian 表示 $\hat G$；
- 可选的相机置信度、Jacobian rank 与 conditioning 诊断。

### 1.2 明确不做什么

第一篇不研究：

- 非单光心鱼眼的 ray origin / entrance-pupil shift，即此前讨论的 $o$ 或 $q$；
- 运行中会变化的 zoom、focus 或逐帧动态内参；
- 相机–LiDAR 外参或时间偏移标定；
- 在完全没有独立运动约束时，同时从零恢复 pose、metric geometry 和完整内参；
- 任意高维神经畸变场的无约束恢复。

这些问题都重要，但放进同一篇会使科学问题失焦，也会重新引入额外 gauge。

### 1.3 小白版符号表

| 符号 | 含义 | 直观解释 |
|---|---|---|
| $\theta$ | 一条入射光线相对光轴的角度 | 光从镜头正前方还是侧面进来 |
| $r(\theta)$ | 该光线在图像上离中心多远 | 鱼眼镜头真正需要标定的“角度到像素半径”映射 |
| $f$ | 投影曲线的总体尺度 | 每一度视角大约占多少像素，不完全等同于普通 pinhole 焦距 |
| $k_1,k_2$ | 低阶径向畸变系数 | 控制外圈相对内圈如何弯曲、拉伸 |
| $K$ | 相机内参或整条 ray model 的统称 | 本文主要指 $r(\theta)$，而不是只看一串系数 |
| $G$ | 3D Gaussian 场景 | Gaussian 的位置、大小、方向、透明度和颜色/SH |
| $o,q$ | 非单光心模型中的 ray-origin 信息 | 本文明确排除，中央相机中所有 rays 共用一个光心 |
| support view | 参与场景拟合的图像 | 训练图像 |
| query view | 不参与该场景拟合的图像 | held-out 测试图像 |
| query PSNR | query 图像的 RGB 重建分数 | 只说明图像像不像，不直接证明内参或 3D 正确 |
| TLS | terrestrial laser scanning | 只作为隐藏的高精度 metric geometry 评价 |

对于简化 KB/等距模型，可写成

$$
r(\theta)=f\,\theta\left(1+k_1\theta^2+k_2\theta^4+\cdots\right).
$$

但本文把 $r(\theta)$ 本身视为物理输出；$f,k_1,k_2$ 只是描述它的一种坐标。最终精度应以全视场的 ray-angle 或 pixel-mapping error 为主，而不是只报参数差。

---

## 2. Motivation：为什么渲染很好，内参和几何仍可能不对

### 2.1 同一张图像误差，有两种解释

当候选鱼眼内参不对时，像素会对应错误的 3D 光线。联合优化可以走两条路：

1. 把共享内参改正确，让所有视图的 rays 回到正确方向；
2. 保留错误 rays，同时移动、拉伸或复制 Gaussians，并改变 opacity/SH，使这些错误 rays 仍看到正确颜色。

第二条路可能继续降低 photometric loss，但它获得的是“与这个错误相机共同适应的场景”，而不是可独立验证的真实相机与真实几何。

```mermaid
flowchart LR
    A[错误鱼眼 K] --> B[像素发出错误 rays]
    B --> C1[相机更新纠正 ray curve]
    B --> C2[GS 移动/变形/改 opacity 与 SH]
    C1 --> D1[高 PSNR + 可复用 K + 正确几何]
    C2 --> D2[也可能高 PSNR + 偏置几何]
    D2 --> E[冻结 K 到新场景或量 metric depth 时暴露]
```

这不是说“错误 $K$ 必然导致所有几何都错”。在纯旋转、远景、平面、窄半径覆盖或某些 critical motion 下，数据本身可能没有足够信息；不同模型也可能在已观测角域产生几乎相同 rays。我们研究的是一个更窄的、可证伪的 practical failure mode：**在本来具有区分信息的多视图数据上，flexible GS 是否抢走了相机更新应使用的局部证据。**

### 2.2 为什么普通 query PSNR 不够

错误相机和变形场景形成的组合，可能沿相似轨迹对未训练帧也能渲染得很好。因此：

$$
\text{high query PSNR}\not\Rightarrow\text{correct }K
\quad\text{and}\quad
\text{high query PSNR}\not\Rightarrow\text{metric geometry}.
$$

query PSNR 仍然有用，但只能作为图像质量指标；物理标定必须额外用：

- 全视场 ray angular / pixel mapping error；
- 隐藏 TLS/depth/mesh 的 metric surface error；
- 冻结 $K$ 后跨场景重建或 SLAM transfer；
- 对真实标定结果的独立比较。

### 2.3 为什么这对机器人会议有意义

机器人通常已经产生连续自然视频和某种运动估计。若能从这些运行数据恢复一个可复用的鱼眼 ray model，就可减少专门标定板流程。但机器人系统真正需要的是可迁移的几何相机，而不只是当前场景上的漂亮渲染。因此，“防止地图替镜头背锅”比“再把一个 $k$ 参数设成 learnable”更接近机器人问题。

---

## 3. 科学问题、假设与证伪

| 编号 | 科学问题 | 可检验假设 | 反例 / Kill 条件 |
|---|---|---|---|
| SQ1 | 固定错误 $K$ 时，flexible GS 能否恢复 RGB、同时损害 metric geometry？ | wrong-$K$+full-GS 的 support RGB 接近 oracle，但隐藏 depth/surface 更差 | 多场景、多 seed 下错误 $K$ 同时使 RGB 与 geometry 明显变差，GS 没有 practical absorption |
| SQ2 | 若 $K$ 可学习，失败是否由 geometry freedom 引起，而非单纯不可观或优化器差？ | appearance/opacity 相同且 geometry 冻结时 $K$ 能回真；只开放 geometry 后 $K$ 停在错误 basin，且直接 3D geometry 变差 | appearance/opacity-only 与 full-GS 都回真，则没有该失败；两者都失败，则优先归因可观性/优化器，而不是 GS geometry |
| SQ3 | GS 更新是否确实包含与共享鱼眼相机相同的 image-space mode？ | standard joint 的 leakage ratio 明显非零，并随错误 $K$ 增大 | measured leakage 一直接近数值噪声，则投影机制没有对象可解决 |
| SQ4 | 去掉该 mode 能否改善物理 $K$ 与几何，而不冻结整个场景？ | protected update 同时降低 ray error 与隐藏几何误差，PSNR 基本保持 | 只改善收敛速度或 PSNR，不改善最终 $K$/geometry；或完整 GS 中优势消失 |
| SQ5 | 方法在哪些运动与视场覆盖下有效？ | $J_K$ 满有效秩、跨半径和跨视角覆盖充分时有效 | 常见机器人轨迹中 $J_K$ 普遍 rank deficient，或结果对阻尼/阈值极敏感 |

这里最关键的是 SQ2。只有“geometry 冻结时能恢复 $K$，geometry 开放后反而不能”这一对照出现，才能把问题有因果地归到 camera–geometry co-adaptation。

---

## 4. 当前已有证据

### 4.1 相机内部参数化：已有积极结果，但尚未接入 GS

附带文档 `/Users/mmvc/Downloads/parameterization.md` 给出的尺度–形状表示为

$$
r_m(x)=r_{0,m}\exp\left(x_0g_{0,m}+x_1g_{1,m}+x_2g_{2,m}\right),
$$

其中：

$$
g_0=\mathbf 1,
\quad g_1=\operatorname{norm}\!\left(t-\operatorname{proj}_{g_0}t\right),
\quad g_2=\operatorname{norm}\!\left(t^2-\operatorname{proj}_{g_0,g_1}t^2\right).
$$

- $x_0$：整体 log-scale；
- $x_1$：外圈相对内圈的 tilt；
- $x_2$：低阶 curvature。

该笔记在另一套自标定 pipeline 中报告：

| 初始化 | 原始 $(f,k_1,k_2)$ | 直接 knots | scale–shape |
|---|---:|---:|---:|
| $f\times0.85,k_1=+0.05$ | $2.57^\circ$ | $3\text{--}4^\circ$ | $0.34^\circ$ |
| $f\times1.15,k_1=-0.04$ | 未报告 | 未报告 | $0.70^\circ$ |

必须保留两个边界：

1. 这是 **参数空间** 的正交化，不是 photometric-loss Hessian 的白化；它改善 conditioning，不会凭空创造缺失的可观信息。
2. 笔记所指的实现路径在当前 checkout 中不存在或尚未核对；当前 DirectFisheye-GS 仍使用固定 KB 参数。因此这部分目前是可迁移的设计资产，不是已完成的 GS 模块。

### 4.2 Oxford OQ01 fixed-$K$ toy

主证据：[`result.json`](../artifacts/oxford_intrinsic_absorption_toy/track1082289_job_17357172/result.json)。

协议：Oxford Spires OQ01 cam0，原生 OPENCV_FISHEYE/KB4，$96\times96$，8 support + 2 held-out query；metric pose 固定；每个 arm 的 $K$ 固定；从相同的 20k TLS scaffold 初始化；topology 冻结；仅 support RGB 训练 800 iterations，seed 20260821。可训练 Gaussian 的 xyz、scale、rotation、opacity 与 SH；TLS depth 不进入训练 loss。

| arm | 最大 ray shift | support PSNR | query PSNR | ray-conditioned query TLS depth MAE | 相对 oracle depth |
|---|---:|---:|---:|---:|---:|
| oracle | 0.000 px | 28.496 dB | 18.897 dB | 0.1080 m | — |
| $f-0.5\%$ | 3.570 px | 28.215 dB | 19.625 dB | 0.1654 m | +5.74 cm / $1.53\times$ |
| $f+0.5\%$ | 3.570 px | 29.193 dB | 19.258 dB | 0.1852 m | +7.72 cm / $1.71\times$ |
| $k_1-0.005$ | 4.337 px | 28.804 dB | 19.655 dB | 0.1905 m | +8.24 cm / $1.76\times$ |
| $k_1+0.005$ | 4.337 px | 28.719 dB | 19.803 dB | 0.1701 m | +6.20 cm / $1.57\times$ |

方向性观察：

- 所有错误 $K$ 的 support PSNR 都在 oracle 的 $\pm0.70$ dB 内；
- 所有错误 $K$ 的 query PSNR 反而更高；
- 所有错误 $K$ 的 ray-conditioned query TLS depth consistency 明显更差。

正式判定仍是 `NOT_SUPPORTED_IN_OQ01_TOPOLOGY_FROZEN_TOY`，因为预注册强阈值没有达到。更重要的是，该 depth metric 同时包含错误 ray sampling 与地图误差；active-opacity Gaussian 的法向位移 p95 也几乎没有系统性恶化。因此当前不能把 depth 差唯一归因于 Gaussian 中心沿法向移动；必须增加统一 oracle rays 下的 map rendering，或直接比较 3D point-to-plane/Chamfer，并重复多 seed。scale、rotation、opacity、SH 或表示/评价细节都可能参与当前排序。

### 4.3 当前到底证明了什么

已经观察到：

- 在固定错误 $K$ 和固定 metric pose 下，当前可塑 GS 可以恢复 support RGB；
- held-out RGB PSNR 也可能偏爱错误 $K$；
- RGB 分数与 ray-conditioned TLS-depth consistency 可以出现方向相反的排序。

尚未证明：

- learnable $K$ 在联合优化中会漂向、或停留在错误值；
- 该现象主要由 xyz/shape 吸收，而不是 appearance/opacity；
- densification 与 floaters 打开后现象更强；
- 该现象能跨 camera、scene、seed 重复；
- 本文提出的 protected update 能解决它。

论文动机可安全写成：

> A motivating Oxford observation shows that held-out rendering quality can rank a wrong fisheye model above the calibrated one while metric depth degrades.

目前不能写成：

> We have proved that joint fisheye-GS optimization necessarily converges to wrong intrinsics.

---

## 5. 方法设计：Camera-Tangent Protected GS

### 5.1 核心直觉

错误内参引起的图像变化并不是任意方向。当前相机只有 $d=3$ 个尺度–形状自由度，因此它在一个数百万像素的 residual vector 中只张成至多 3 维局部子空间。

我们允许相机更新使用这 3 个方向，但不允许 GS 的实际更新复制这 3 个方向。这样不是冻结场景，而是只从数百万维场景更新中删除至多 3 个局部方向。

```mermaid
flowchart TB
    R[多视图 photometric residual] --> J[估计共享鱼眼切空间 Jx]
    J --> K[3D GN 更新相机 scale/tilt/curvature]
    R --> U[普通 Adam 产生 GS 候选步 u]
    J --> P[投影器]
    U --> P
    P --> UP[安全步 u_perp]
    UP --> G[更新 Gaussian；其一阶图像变化与相机切空间正交]
```

### 5.2 相机表示

令 $x=(x_0,x_1,x_2)$，用第 4.1 节的尺度–形状基定义单调 $r_x(\theta)$。连续曲线可由过原点的 monotone PCHIP 或具有解析导数的低阶单调基构造。

最终方法应报告整条 ray curve 的误差。若下游必须使用 KB，可：

1. 直接把 $r_x(\theta)$ 作为 LUT/central-camera model 部署；或
2. 在全视场按 angular weighting 拟合回 KB，并单独报告拟合损失。

主实验先固定 $c_x,c_y$ 以隔离径向问题；完整版本可把 principal-point 的两个平移 mode 加入 $x$，届时核心求解由 $3\times3$ 变为 $5\times5$。不能在没有实验的情况下声称已完成完整内参。

### 5.3 对“吸收”的局部定义

堆叠多视图 residual：

$$
e(x,G)=\mathcal R(x,G)-I,
\qquad
J_x=\frac{\partial e}{\partial x},
\qquad
J_G=\frac{\partial e}{\partial G}.
$$

若存在一个场景更新 $\delta G$，使

$$
J_G\delta G\approx-J_x\delta x,
$$

那么候选相机变化在图像空间可被场景变化抵消；这就是本文所说的 **camera–scene absorption / leakage**。它是当前线性化下的定义，不是全局不可识别性定理。

### 5.4 相机更新

令 $W$ 为停止梯度的 robust IRLS 权重。相机使用低维阻尼 Gauss–Newton：

$$
\Delta x
=-\left(J_x^\top WJ_x+\lambda I\right)^{-1}J_x^\top We.
$$

配合：

- trust region；
- 单调性与 FOV 合法性检查；
- $J_x^\top WJ_x$ 的 singular values、effective rank 与 condition number；
- 多视图、跨半径 stacked batch。

尺度–形状参数化减少参数内部的斜谷；必要时再对 $J_x$ 做 $W$-QR/whitening，仅改善数值稳定性，不改变它张成的 image-space subspace。

### 5.5 受保护的场景更新

令 $\phi$ 表示全部连续 GS 参数：means、scales、rotations、opacity、SH。普通 Adam 在应用前产生实际候选步 $u$。定义

$$
C=J_x^\top WJ_\phi\in\mathbb R^{d\times n}.
$$

我们求离原候选步最近、但不能产生相机切空间图像变化的步：

$$
u_\perp
=\arg\min_v\frac12\|v-u\|_2^2
\quad\text{s.t.}\quad Cv=0.
$$

严格等式约束的欧氏投影解为

$$
u_\perp^{\mathrm{exact}}
=u-C^\top\left(CC^\top\right)^\dagger Cu,
$$

其中 $\dagger$ 表示 Moore–Penrose pseudoinverse；等价实现可用 rank-revealing QR/SVD。若考虑正定 optimizer metric $M$，严格解为

$$
u_\perp^{\mathrm{exact}}
=u-M^{-1}C^\top
\left(CM^{-1}C^\top\right)^\dagger Cu.
$$

数值上也可使用 ridge-relaxed operator

$$
u_\perp^{(\mu)}
=u-C^\top\left(CC^\top+\mu I\right)^{-1}Cu,
$$

但当 $\mu>0$ 时一般只有 $Cu_\perp^{(\mu)}\approx0$，不能把它称为严格等式约束的闭式解。主实验应同时报告 exact effective-rank projection 与 damped variant。

首版实现最安全的方式不是投影 raw gradient，而是先根据 Adam 的 moments 和预条件得到真正准备施加的 $u$，再投影该实际步。否则 Adam 会破坏正交性。

### 5.6 局部性质

对于 pseudoinverse/QR 实现的精确投影，在数值有效行空间内有

$$
J_x^\top WJ_\phi u_\perp=0,
$$

等价于对任意相机方向 $a$：

$$
(J_xa)^\top W(J_\phi u_\perp)=0.
$$

因此，在当前线性化的一步内，GS 更新产生的图像变化不能复制任何共享尺度–形状相机 mode。

这个性质只是一阶、局部的。它不保证：

- 全局唯一内参；
- critical motion 下可观；
- 多步非线性更新永远不绕回；
- split/prune 等离散拓扑操作满足同一证明；
- 相机模型失配、动态物体、rolling shutter 或错误 pose 不会被 $K$ 吸收。

### 5.7 不显式构造巨大 $J_G$

设 $j_i$ 是 $J_x$ 的第 $i$ 列。$C$ 的第 $i$ 行转置为

$$
c_i=J_G^\top Wj_i,
$$

可通过一次 VJP 得到。对于 $d=3$，只需三次 VJP 和一个 $3\times3$ solve，不需要显式存储像素数乘场景参数数的 Jacobian。

当前 `code/DirectFisheye-GS-raygauge` 的自定义 rasterizer 不会对 $f$ 或 KB $k$ 返回反向梯度：$f$ 进入 settings 时是 Python float，KB 参数位于非 Tensor settings 对象，backward 对该输入返回 `None`。因此最短 v0 路径是：

1. 用 $x_i\pm h_i$ 的完整 forward render 做中心有限差分，得到三个 photometric camera-tangent images $j_i$；
2. 用这些 $j_i$ 解低维 GN；
3. 把 $j_i$ 当作 stop-gradient image，通过现有 scene backward 计算 $J_G^\top Wj_i$；
4. 投影实际 Adam step。

这种做法不要求先修改 CUDA backward，但必须做步长扫描和多尺度 directional finite-difference check。生产版若改解析梯度，必须同时覆盖 projected mean 与 covariance/conic 路径；只给 Gaussian mean 路径补 $dL/dK$ 会是不完整梯度。

### 5.8 Densification 与拓扑

连续投影不能自动约束 split、clone、prune。研究顺序应是：

1. fixed topology 验证连续机制；
2. full topology 中，用投影后的 mean-step 或 camera-orthogonal residual 生成 densification score；
3. 每次 topology 变化后重新线性化并重新估计 $J_x$；
4. 记录每类参数和拓扑事件产生的 camera-mode image energy。

如果方法只在关闭 densification、SH 或 opacity 时有效，论文 claim 必须收窄；若完整 GS 中完全失效，则主方法应被 kill。

### 5.9 Pose、曝光与动态像素

第一版固定独立 pose，原因是错误 pose 也可复制相机 mode。随后可允许小 pose correction，但必须：

- 加独立 odometry covariance prior；
- 把 pose tangent 作为显式 nuisance subspace 共同分析；
- 分别报告 camera–pose 与 camera–scene leakage；
- 不能在 query evaluation 时自由 photometric-optimize pose，再把 PSNR 当相机证据。

曝光、white balance、动态 mask 应作为独立 nuisance 处理。否则径向 illumination、vignetting 或动态物体可能被错误分配给 $K$。

### 5.10 训练伪代码

```text
input: native fisheye frames I_v, independent/anchored poses T_v,
       initial monotone ray curve r_0, initial Gaussians G_0

for each multi-view, radius-diverse batch:
    # Camera phase
    render residual e and robust weights W at the current (x, G)
    estimate J_x with 3 central finite-difference render pairs at the same point
    inspect rank / conditioning of J_x^T W J_x
    form a damped 3D Gauss-Newton camera proposal delta_x

    # Scene phase from the same linearization
    obtain the actual Adam-preconditioned scene proposal u from the same e, W
    compute c_i = J_G^T W j_i at the same (x, G), i = 1..3
    form C from c_i and project u -> u_perp
    accept/apply (delta_x, u_perp) together under the trust-region checks
    relinearize on the next iteration

    if densification step:
        score split/clone using protected signal
        modify topology and immediately relinearize

output: shared r_x(theta), per-scene G, rank/conditioning/leakage logs
```

### 5.11 机制诊断量

定义精确的相机子空间投影

$$
P_x=J_x\left(J_x^\top WJ_x\right)^\dagger J_x^\top W,
$$

以及实际场景步的 leakage：

$$
\operatorname{Leak}(u)
=\frac{\|P_xJ_Gu\|_W}{\|J_Gu\|_W+\epsilon}.
$$

若使用 $\lambda>0$ 的 inverse，则得到的是 damped operator 而非幂等 projector，必须明确标为 approximate leakage。无论哪种实现，都要用 **实际施加后的参数步产生的 render difference** 再测一次 empirical leakage；只检查理论向量的内积不足以发现 Adam、visibility、sorting、clamping 和 topology 的绕过。

---

## 6. 最小因果实验与完整实验计划

### 6.1 先证明 joint-$K$ 问题真的存在

以当前 depth consistency 退化最大的 $k_1-0.005$ 为第一组错误初始化。为只切换 geometry freedom，定义：

- A：训练完全相同的 appearance/visibility 参数，即 SH 与 opacity；冻结 xyz、scale、rotation 和 topology；
- G：在 A 的基础上再开放 xyz、scale 与 rotation；topology 仍固定。

| arm | $K$ | 场景自由度 | 目的 | 当前状态 |
|---|---|---|---|---|
| 1 | oracle fixed | G | metric reference | 已有 fixed-$K$ 结果 |
| 2 | wrong fixed | A | appearance/opacity 能否补偿 | 待跑 |
| 3 | wrong fixed | G | fixed-$K$ positive/profile control | 已有 fixed-$K$ 结果 |
| 4 | wrong init, learnable | A | geometry 不能动时 $K$ 是否回真 | 待跑 |
| 5 | wrong init, learnable | G | 核心 joint-$K$ absorption arm | 待跑 |
| 6 | oracle init, learnable | G | 真值初始化是否漂移 | 待跑 |

因果判读：

- arm 4 回真、arm 5 留错，且 arm 5 RGB 不差、但在统一 oracle rays 或直接 3D point-to-plane/Chamfer 下 geometry 更差：支持 geometry absorption；
- arm 4、5 都回真：当前 fixed-$K$ 现象不构成 joint-$K$ 失败；
- arm 4、5 都不回真：优先诊断可观性、数值参数化或优化器，不能归因 GS；
- arm 2 已能完全补偿：appearance/opacity 是主要通道，主方法必须保护全部 scene 参数而非只保护 geometry。

补充消融再把 A 拆成 SH-only 与 SH+opacity，以量化 opacity/visibility 的独立贡献；但核心 arm 4/5 必须保持 SH、opacity、初始化、optimizer 和 topology 完全相同，只切换 xyz/scale/rotation，才可归因 geometry freedom。

只有该矩阵支持 SQ2 后，才值得投入完整 protected renderer/optimizer。

### 6.2 方法对照

至少比较：

1. fixed calibrated $K$ + DirectFisheye-GS oracle；
2. raw KB $(f,k_1,k_2)$ + standard joint；
3. scale–shape $r(\theta)$ + standard joint；
4. raw KB + protected update；
5. scale–shape + protected update（full）；
6. residual projection 的廉价版本；
7. support/query cross-fit baseline；
8. optional LiDAR-anchored upper bound，但不能与主方法混为一谈。

必要消融：

- geometry-only projection vs all-scene-parameter projection；
- raw gradient projection vs actual Adam-step projection；
- fixed topology vs protected densification vs ordinary densification；
- $f$、$k_1$、$k_2$ 单独与联合扰动；
- 窄/宽 radial coverage；
- pure rotation、forward motion、sideways parallax、mixed 6-DoF；
- pose fixed、pose prior、pose free；
- shuffled camera-tangent negative control：保留相同 rank/energy，但打乱像素或视图对应；
- $\lambda,\mu$、finite-difference step、camera-update frequency 的敏感性。

### 6.3 数据

推荐三层证据：

1. **Exact synthetic central fisheye**：精确 $K$、depth、mesh 和 pose，用于因果、梯度与 critical-motion 扫描；
2. **Oxford Spires native fisheye**：独立 metric pose 与 TLS，至少 3 个局部轨迹、多个半径覆盖和 seed；
3. **真实多相机/多场景 transfer**：在 scene A/B 估计共享 $K$，冻结后用于未见 scene C；可补 EuRoC/TUM-VI 等有独立标定参考的数据，但要核对原生投影和评价协议。

### 6.4 主指标

相机：

- full-FOV ray angular RMSE / max error；
- $r(\theta)$ pixel-mapping RMSE，按角度与图像半径分桶；
- $J_x$ singular spectrum、effective rank、condition number；
- $f,k$ 参数误差只作为辅助。

几何：

- query TLS radial-depth MAE 与 coverage；
- point-to-plane / Chamfer / normal error；
- 不做会掩盖 metric deformation 的自由 Sim(3) 对齐；
- oracle-pose 条件下报告绝对尺度。

机制：

- predicted 与 empirical leakage；
- 各参数组对 camera mode 的贡献；
- topology event 前后的累计 leakage。

图像与迁移：

- support/query PSNR、SSIM、LPIPS，仅作为图像质量；
- frozen-$K$ unseen-scene performance；
- 可选下游 SLAM ATE/RPE，但不能用同一待估 $K$ 生成“独立”pose GT。

### 6.5 Success 与 Kill 标准

继续投入 / GO 需要同时满足：

1. SQ2 的 6-arm 因果矩阵表明 full GS freedom 会让 learnable $K$ 比 appearance/opacity-only 更容易留在错误 basin；
2. standard joint 有可重复、显著非零的 empirical leakage；
3. protected update 在至少 3 条独立轨迹、多个 seed 上同时改善 ray error 与隐藏 metric geometry；
4. query rendering 不出现不可接受的系统退化；
5. frozen-$K$ 到新场景的优势仍存在；
6. full topology / appearance 下仍有效。

主线应被 KILL 或大幅降级，如果：

- learnable $K$+full GS 在合理初始化范围内稳定回真；
- appearance/opacity-only 与 full-GS 的 $K$ 行为无差异；
- protected update 只改善速度或 PSNR，不改善物理 $K$ 与 geometry；
- 优势只来自关闭 SH、opacity 或 densification；
- 常见机器人轨迹的 $J_x$ 普遍缺秩；
- finite-difference / analytic gradient 无法通过方向导数验证；
- 改善可被普通 damping、CamP-style whitening 或简单 scene regularization 完全替代。

完整方法跑之前应冻结具体数值阈值；不能根据结果事后降低当前 Oxford toy 的既有 $2\times$ 判据。

---

## 7. 风险与可能踩的坑

| 风险 | 会出现什么假象 | 必须做的检查 | 处理方式 |
|---|---|---|---|
| fixed-$K$ 现象不等于 joint-$K$ 失败 | 错 $K$ 被强行固定，当然只能由场景适应 | 第 6.1 节 6-arm matrix | SQ2 不成立就停止主线 |
| appearance 而非 geometry 在补偿 | depth consistency 变差但 Gaussian 中心法向位移不明显 | SH-only、SH+opacity、geometry-enabled 分解 | 主方法保护全部连续 scene 参数；分别报告通道 |
| pose 也在吸收 | $K$ 看似改善，轨迹却偏了 | fixed independent pose 与 pose-free 对照 | 首版固定 pose；之后加 covariance prior 与 pose tangent |
| 相机模型失配 | rolling shutter、非中央性、偏心畸变被 $K$ 或 $G$ 吸收 | synthetic central control、真实残差空间图、分半径/方位统计 | 收窄 claim；必要时扩模型但不混入首版 |
| $c_x,c_y$ 未估 | 径向参数替 principal-point error 背锅 | principal-point perturbation factorial | 主实验固定并声明；成熟后加两个 tangent modes |
| $J_x$ 缺秩或近共线 | 3×3 solve 对噪声极敏感 | singular values、rank、damping sweep | 只在有足够 radial/motion coverage 时更新；否则报告不可观 |
| Adam 破坏投影 | 公式上正交，实际应用后又有 leakage | 测 applied-step render difference | 投影 Adam 实际候选步或使用 optimizer-metric projector |
| 多步非线性绕过 | 每一步近零，但累计 scene deformation 仍像相机模式 | step-wise 与 cumulative leakage | 小步、重线性化、累计监控 |
| densification 绕过 | 新 Gaussian/floaters 复制相机误差 | topology-off/on 与事件级 leakage | protected score + topology 后重线性化 |
| 真几何更新碰巧像 camera mode | 方法错误阻止 geometry，把误差塞给 $K$ | oracle-$K$ hidden geometry、synthetic causal scene edit | 若 $K$ 更准但 geometry 更坏则 kill；加入 nuisance analysis |
| finite difference 不稳定 | 不同 $h$ 得到相反 $J_x$ | 多尺度 central-difference 与方向导数测试 | 选择稳定区间；必要时实现完整 analytic $dL/dK$ |
| renderer 的 $K$ backward 不完整 | 只对 projected mean 求导，遗漏 covariance | CUDA path-by-path gradient audit | v0 用 full-render finite difference；解析版必须全链路验证 |
| TLS 泄漏进训练 | 方法实际变成 LiDAR-assisted calibration | 审查 loss graph 与数据 loader | TLS 只在离线 evaluator；训练进程不得读 GT depth |
| TLS/pose 自身有偏 | oracle $K$ 反而不一定是 metric 最优 | calibration replay、registration uncertainty、多个区域 | 报 uncertainty；跨 scene/camera 重复，不凭一个 crop 下结论 |
| query 太近或轨迹同质 | wrong scene 对 query 也泛化 | baseline/rotation/bearing separation；complementary motion | query PSNR 不作物理主指标；加入跨场景 frozen-$K$ |
| 参数化收益与投影收益混淆 | full method 好，但不知道是哪层起作用 | 2×2 factorial | 分开声称 conditioning 与 leakage removal |
| 方法只是已知数学换名 | 审稿人指出 Schur/VarPro/gradient surgery/CamP | formal related-work collision search | novelty 放在具体 fisheye-tangent exclusion、densification 延伸和 metric validation，不声称发明投影数学 |
| 计算量过高 | 每步 6 次额外 render 不实用 | camera update 间隔和 runtime profile | $J_x$ 每 $L$ 步更新、batch/vectorized FD、缓存短期 tangent |
| 曲线不能部署到 KB | ray curve 准但下游只接收 KB | LUT 与 KB refit 双输出 | 以 ray error 为主，报告 KB refit residual |

---

## 8. 与已有工作的边界

### 8.1 不能再 claim 的宽贡献

不能声称：

- 首次从自然视频做鱼眼内参自标定；
- 首次不用棋盘格或显式 feature；
- 首次联合优化内参、pose、3D 与 photometric loss；
- 首次在 NeRF/GS 中优化 lens distortion；
- 首次防止 neural scene 吸收 calibration error；
- 首次使用正交化、Schur complement、variable projection 或 gradient projection。

### 8.2 最相关工作

| 工作 | 已经覆盖什么 | 与当前设计的关键差别 |
|---|---|---|
| [Fang et al., ICRA 2022](https://arxiv.org/abs/2112.03325) | raw video、UCM/EUCM/DS、photometric depth/pose/intrinsics 联合学习 | 依赖训练的 depth/pose networks；没有 GS-specific camera-mode leakage 排除与 metric scene 评价 |
| [DroidCalib, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Hagemann_Deep_Geometry-Aware_Camera_Self-Calibration_from_Video_ICCV_2023_paper.html) | learned dense correspondences + differentiable self-calibrating BA | 不是 feature/descriptor/pretrained-network free；也明确受 critical motion 影响 |
| [SC-NeRF, ICCV 2021](https://arxiv.org/abs/2108.13826) | NeRF 与 generic camera、pose 联合优化，并有 projected-ray-distance | fisheye 条件下 feature constraint 受限；没有本文的 GS update exclusion 与独立 metric geometry protocol |
| [CamP, SIGGRAPH Asia 2023](https://arxiv.org/abs/2308.10902) | 用 proxy whitening 改善 camera parameter conditioning | 解决数值预条件，不直接禁止 scene update 复制 camera image mode |
| [Self-Calibrating GS, ICCV 2025](https://arxiv.org/abs/2502.09563) | large-FOV 原图上联合优化 lens field、intrinsics、pose 与 GS | 是最强任务碰撞；当前可能空间只在物理可复用 $K$、metric geometry 和明确 anti-leakage mechanism |
| [SOAC, CVPR 2024](https://arxiv.org/abs/2311.15803) | 通过跨 sensor representation 减少 calibration–scene co-adaptation | 多传感器 extrinsic/time calibration，不是单中央鱼眼 intrinsic tangent protection |
| [TLC-Calib](https://arxiv.org/abs/2504.04597) | fixed LiDAR anchor Gaussians、metric odometry、跨场景 extrinsic transfer | 需要 LiDAR geometry，输出 extrinsic；本文使用 image-only calibration loss conditioned on independently anchored poses，不使用 metric geometry supervision，TLS 仅评价 |
| [Peng et al.](https://arxiv.org/abs/2504.09129) | GS 中 refine pinhole intrinsics/pose，并有 LiDAR/IMU、feature constraints | 先棋盘格标定并去畸变，且 $K$ 只在约 $\pm2\%$ 内精修，不是 raw unknown-fisheye calibration |
| [Zhuang et al., IROS 2019](https://arxiv.org/abs/1907.13185) | 严格展示特定 two-view forward-motion 下 radial distortion–depth ambiguity | 支持退化风险，但不能把特定理论退化泛化成所有 GS 数据都不可识别 |

此前针对 support/query + shared-$K$ 方案的 scoop 记录在 [`step7.md`](../scoop_check_gs_intrinsic_absorption_20260821/step7.md)。其结论不能自动证明当前 camera-tangent exclusion 有 novelty；当前机制仍需单独做正式 collision search。

### 8.3 当前最安全的 prospective claim

中文版：

> 我们研究 raw central-fisheye Gaussian reconstruction 中的 camera–scene update leakage：共享鱼眼模型与可塑场景可从同一 photometric residual 获得相互补偿的更新。我们用尺度–形状 ray curve 表示相机，并从每个实际 GS 更新中移除可由共享鱼眼切空间解释的图像模式；恢复结果用隐藏 metric geometry 与跨场景冻结内参验证，而不只用渲染 PSNR。

英文版：

> We study camera–scene update leakage in raw central-fisheye Gaussian reconstruction. We parameterize the shared camera as a scale–shape ray curve and remove from every applied GS update the image-space modes spanned by the fisheye camera tangent. Physical calibration is evaluated by hidden metric geometry and frozen-intrinsic transfer, rather than rendering quality alone.

在完成当前机制的正式 novelty search 前，不加 “first”。

---

## 9. 可能的 ICRA 论文结构

### 9.1 工作标题

- **Don’t Let the Map Bend the Lens: Camera-Tangent Protected Fisheye Self-Calibration in Gaussian Splatting**
- **Who Owns the Residual? Protecting Fisheye Intrinsics from Scene Co-Adaptation in Gaussian Splatting**
- **Camera-Tangent Protected Gaussian Splatting for Reusable Fisheye Calibration**

### 9.2 预期贡献；当前均为待验证表述

1. **Problem and diagnosis**：定义并因果验证 fisheye intrinsic absorption，而不是把低 rendering loss 当作正确 calibration 的代理。
2. **Two-level decoupling method**：尺度–形状 ray curve 处理相机内部 conditioning；camera-tangent protected update 处理 camera–scene leakage，并延伸到 densification。
3. **Physical evaluation protocol**：用 full-FOV ray error、隐藏 metric geometry、leakage 和 frozen-$K$ cross-scene transfer 评价，而不是只报 PSNR。

若 SQ2 不成立，第 1、2 条不能成立；可保留的只会是较弱的 conditioning-aware parameterization 或评价观察。

---

## 10. 实现路线

| Milestone | 目标 | 必须产物 | 状态 |
|---|---|---|---|
| M0 | 固化科学定义、边界与 kill criteria | 本文档 | 完成 |
| M1 | 建立可学习 $K$ 的最小 forward-FD GN | $J_x$ gradient-check、$K$ trajectory | 待做 |
| M2 | 完成 6-arm joint-$K$ 因果矩阵 | Oxford + exact synthetic result JSON | 待做 |
| M3 | 实现 fixed-topology protected actual-Adam step | empirical leakage、ray/geometry metrics | 待做 |
| M4 | 接入 scale–shape curve与 principal-point scope | 2×2 parameterization/projection factorial | 待做 |
| M5 | protected densification 与全场景能力 | topology-off/on ablation | 待做 |
| M6 | 多轨迹、多 seed、跨场景 frozen-$K$ | 主结果表与失败图谱 | 待做 |
| M7 | 当前机制的专门 scoop check 与 ICRA 写作 | claim table、related work、draft | 待做 |

M2 是第一个真正的 GO/KILL 门。M2 未支持 geometry-induced joint-$K$ failure 时，不应先大规模实现 M3–M5。

---

## 11. 决策日志

### 2026-08-21：从宽泛“无板鱼眼自标定”收窄

- 放弃“自然视频做鱼眼 intrinsic self-calibration 没人做”的说法；Fang、DroidCalib、早期 automotive self-calibration 等都已覆盖。
- “feature-free”单独不构成 novelty；Fang 已经使用 dense photometric view synthesis，而不依赖手工 keypoints/lines。

### 2026-08-21：排除非单光心 $q/o$ 主线

- 非中央 ray origin 对少数镜头和近距离场景重要，但会把论文变成 generalized-camera / entrance-pupil calibration。
- 第一篇锁定中央鱼眼，把相机物理对象定义为共享 $r(\theta)$。

### 2026-08-21：否决“只把 $f,k$ 设 learnable”

- Self-Calibrating GS 已正面覆盖 raw large-FOV camera + pose + scene joint optimization。
- 单纯给 DirectFisheye-GS 增加可学习 KB 参数只会被视为明显扩展。

### 2026-08-21：问题改为“渲染正确不等于物理标定正确”

- 关注错误内参是否被 flexible GS 的 geometry/appearance 吸收。
- 评价从 PSNR 转向 ray、metric geometry 与 frozen-$K$ transfer。

### 2026-08-21：Oxford fixed-$K$ toy

- 得到“wrong $K$ 的 query PSNR 更高、ray-conditioned TLS depth consistency 更差”的方向性排序；尚不能据此断言 map geometry 已经变坏。
- 严格保留 `NOT_SUPPORTED_IN_OQ01_TOPOLOGY_FROZEN_TOY`，因为既有强判据未通过且没有 learnable $K$。

### 2026-08-21：不把 LiDAR anchor 或 support/query 当主方法

- LiDAR anchor 会把论文推向 LiDAR-assisted calibration，并与 TLC-Calib 形成明显组合风险；保留为 hidden evaluation 或 oracle upper bound。
- query split 只能减少同帧记忆，不保证排除可沿轨迹泛化的错误几何；当前 toy 中错误 $K$ 的 query PSNR 反而更高。

### 2026-08-21：选定 camera-tangent protected update

- 连续地分配 residual ownership，而不是为参数打“冻结/通过”标签。
- 只移除 scene update 中与共享鱼眼切空间重合的局部方向；其余 GS 表达能力保留。
- 数学与 Schur/gradient projection 有亲缘，novelty 必须依靠问题特化、densification 机制和 metric evidence，而不是投影公式本身。

---

## 12. 权威本地材料

当前主实验与协议：

- [`result.json`](../artifacts/oxford_intrinsic_absorption_toy/track1082289_job_17357172/result.json)
- [`scene_manifest.json`](../artifacts/oxford_intrinsic_absorption_toy/track1082289_job_17357172/scene_manifest.json)
- [`preparation_receipt.json`](../artifacts/oxford_intrinsic_absorption_toy/track1082289_job_17357172/preparation_receipt.json)
- [`Oxford toy README`](../hpc/oxford_intrinsic_absorption_toy/README.md)

参数化输入：

- `/Users/mmvc/Downloads/parameterization.md`

已有对比和 novelty 记录：

- [`video_fisheye_intrinsics_comparison.md`](../video_fisheye_intrinsics_comparison.md)
- [`scoop_check_gs_intrinsic_absorption_20260821`](../scoop_check_gs_intrinsic_absorption_20260821/)
- [`previous IdeaSpark candidate`](../ideaspark_run/gs-geometry-coadaptation/phase4/idea.std.zh.md)（历史 cross-fit 方案，不是本文当前方法）

当前 renderer 关键实现：

- [`gaussian_renderer/__init__.py`](../code/DirectFisheye-GS-raygauge/gaussian_renderer/__init__.py)
- [`diff_gaussian_rasterization/__init__.py`](../code/DirectFisheye-GS-raygauge/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py)
- [`rasterize_points.cu`](../code/DirectFisheye-GS-raygauge/submodules/diff-gaussian-rasterization/rasterize_points.cu)
- [`backward.cu`](../code/DirectFisheye-GS-raygauge/submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu)

---

## 13. 下一步唯一优先事项

不要先继续扩方法，也不要先写 full paper。下一步只做：

> **在 exact synthetic 与同一 Oxford track 上完成第 6.1 节的 learnable-$K$ 6-arm causal matrix，并验证 full-GS freedom 是否让 $K$ 比 appearance/opacity-only 更难回到正确 ray curve。**

这个结果将决定 CTP-GS 是一个真实需要的方法，还是一个针对不存在问题的漂亮投影。
