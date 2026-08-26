# 论文大纲 / Content Table:前馈 rig 一致性鱼眼自标定

创建 2026-08-25(用户口述要点 + 证据映射)· 分支 `fisheye-stage1` · 目标 ICRA 2027(截稿 2026-09-15)
证据状态标记:✅ 已证实(有数字+多域/对照) · 🟡 部分证实(单域或需措辞限定) · ⚠️ 待补/当前证据不支持强版本

## 0. 一句话定位

**在经典 SfM 失效的场景(少帧、纯旋转、前向运动、低共视、无特征)做鱼眼自标定,
且方法自带 GT-free 的失败检测;信号不依赖特定骨干网络。**
(不写成"更准的标定"——COLMAP in-basin 0.09° 比我们准。)

## 1. 方法要点(Method 章)

文档:`docs/real_fisheye_stage2_report.md`(方法主文档,§4.2 通道/gate、§4.4 参数化与基)
· 早期动机与 rig 设计:`docs/fisheye_stage1_report.md`

| 要点 | 内容 | 证据源 |
|---|---|---|
| 1.1 r(θ) 曲线参数化 ✅ | 不优化/不比较原始内参(f,k1,k2 补偿谷退化),投影模型 = θ→r 曲线本身(PCHIP 过 knot 16/32/48/64°);精度指标 = 逐 knot r 误差 + 模型角差 | stage2 报告 §4.4;`real_selfcalib_curve.py` |
| 1.2 虚拟 rig 一致性信号 ✅ | 单鱼眼帧重采样为共光心 5 视图针孔组(相对运动=已知纯旋转);候选内参错 → 视图错误扭曲 → 前馈网络预测位姿违反已知 rig 结构 | 同上;`make_rig_views` |
| 1.3 双通道 + 运动 gate ✅ | trans 通道(视差敏感,平移丰富时无偏)与 rot 通道(纯旋转下最准);通道角色随运动构成反转;GT-free gate:旋转/视差比 ≲2 且视差 ≳0.01 rad(真实+仿真双域验证) | stage2 §4.2d–f;gate_curve |
| 1.4 border-free rig 设计律 ✅ | rig 角点覆盖 ~60–66°;70–89° 环带毒化 loss(+5–10% 焦距偏差);配置需端到端验证(1D 无偏 ≠ 3D 无偏) | stage2 §4.2b/4.2c |
| 1.5 scale+shape 正交基 ✅ | log 尺度 + 2 个对尺度 Gram-Schmidt 正交的形状模(动形状不动均值,杀 f↔k1 谷);对坏初值 8× 改善 | stage2 §4.4-(3) |
| 1.6 抗混叠 supersample 🟡 | remap 走样是 jitter 的部分根因(消 35–45% ripple);SNR 修复非偏差修复 | warp_jacobian_check |

## 2. vs COLMAP:四个优势场景(核心对比章)

文档:(a)(d) `docs/real_fisheye_fewframe_experiments.md`(实验 1/2 + COLMAP 调参)
· (b) `docs/real_fisheye_stage2_report.md` §4.2d–f(纯旋转段 + COLMAP 静默失败)
· (c)(d) `docs/oxford_spires_report.md`(前向简并机制量化 + 单目采样率失效)
· COLMAP 基线总表:`docs/real_fisheye_stage2_report.md` §4.5

| 场景 | 我们 | COLMAP | 状态 | 证据源 |
|---|---|---|---|---|
| (a) 只有 2 帧 | 0.19–0.78°(gap 0.25–8 s 全部可用,对 baseline 不敏感) | **全灭**(任何 gap、含 GT 精确初值、极限放松参数仍 "bad initial pair" —— 结构性) | ✅ | fewframe 实验 1;N=3/4 靠 relaxed 调参救回须如实报告 |
| (b) 纯旋转 | rot 通道 0.161–0.209°(近无偏,史上最好) | **静默失败**:注册 9/9、4800 点、无警告,但内参错 2.7–3.1° | ✅(单段;第二段待补) | 真实 X5 frames 5395–5515;stage2 §4.2f |
| (c) 前向运动(行进方向≈光轴) | trans 通道同样简并,但**通道切换(rot)仍可用**(Oxford 干净场景 0.49–1.12°) | 单目在前向+低采样率组合下 8 窗口仅 1 成功;其 init 门槛(fwd=0.95)天生排斥前向初始化对 | 🟡 措辞:优势=有通道可切,不是免疫 | Oxford 报告发现 1/3(机制已量化:heading-axis 夹角 7–11° vs Hilti 53–55°) |
| (d) 帧间隔久 / 大基线 / 低共视 | 2 帧 gap 8 s 仍 0.55°;Oxford 0.7–1.3 Hz 稀疏采样下可用 | Oxford 单目因采样率不足失效(三目池化才能救);Hilti/Oxford 基线-成败规则相互矛盾=脆弱 | 🟡(直接控制变量实验未做,证据为两域观察) | fewframe 实验 1;Oxford 发现 3 |

另加(不在用户清单但已证实,建议保留):**无特征/低纹理**——feature-free 叙事的原始动机;
COLMAP 依赖特征,我们的逐视图 GT-free 失败门控可剔除天花板/白墙视图(replica_outer §5.3)。

## 3. vs DroidCalib:严重畸变 / 超广角

文档:`docs/droidcalib_baseline.md`(移植/补丁/结构性失效/全部数字)
· 诚实限定行:`docs/oxford_spires_report.md`(短窗口 0.91°、动态场景 0.67°)

| 场景 | 我们 | DroidCalib | 状态 |
|---|---|---|---|
| 超广角全幅 wide200(128° 角点) | **0.10°**(全幅直接可用) | 全幅从任何初值发散(θ>90° 光线被 z=1 归一化折叠,结构性);裁剪到 <90° 后 1.17–1.59° | ✅ |
| 真实 X5 全幅 1600²(178°,黑角) | **0.34°**(黑角免疫) | 全幅发散(无 mask 支持);裁剪 c1130 去黑角后 1.42–1.49°(informed init c810 最好 1.08°) | ✅ |
| Replica room0(~89° 角点) | **0.12–0.25°** | 1.07–1.43° | ✅ |
| 纯旋转段 | **0.16–0.21°** | 7–18°;keyframe 放松抢救反而爆到 32–180°(深度参数化 BA 的零视差简并,不可调参修复) | ✅ |
| 长序列稀疏采样(Oxford 0.7–1.3 Hz) | 可用(rot 通道 0.49–2.5°) | 长序列(343–366 帧)**全部发散**;仅 30 帧短窗口可用(8/9 收敛,均值 ~0.91°) | ✅ |
| 结构性缺陷(写入其方法边界) | — | ξ>1 NaN 崩溃(未打补丁在我们所有序列全崩,最优 ξ 全 >1)、init 悖论(GT 族初值 ξ≈1.7 反而发散)、1/9 **静默发散**无自检(66.5° 表面正常完成);其论文评测包络仅 ≤51° 角点 | ✅ |
| **诚实限定** | Oxford 126° 中鱼眼干净场景同档(我们 1.12/0.49 vs 其 0.93/0.38),动态场景(bodleian)它最稳(0.67°,BA outlier 剔除天然过滤动态物体) | 对比范围限定于超广角/黑角/纯旋转/长序列,不能泛化为"全面胜" | ✅(限定即诚实) |

## 4. vs AnyCalib:多帧决定性胜,单帧平手

文档:`docs/anycalib_baseline.md`(多帧四镜头域全表 + 消融)
· 单帧对比与机理:`docs/singleframe_anycalib_comparison.md`(整合存档;原始记录
`docs/real_fisheye_fewframe_experiments.md` 实验 3–3f)

| 场景 | 我们 | AnyCalib | 状态 |
|---|---|---|---|
| 多帧 wide200(其最弱镜头) | 十帧 **0.10°** | 十帧中位聚合 2.20°(**22×,主打数字**) | ✅ |
| 多帧其余镜头 | room0 0.12–0.25 / Oxford 0.49–2.5 | 0.82 / 2.38–4.37 | ✅ |
| 多帧 X5(其舒适区:精确等距=其训练分布) | 0.34° | 0.29°(平手,如实报) | ✅ |
| 单帧 | X5 各赢一半(内场 0.29 vs 0.51 赢,全盘 1.26 vs 0.89 输);wide200 平局偏它 | — | ✅ |
| 单帧机理(学术贡献点) | **短板同位**(它的弱区=大角度=我们单帧盲区)+ **焦距缩放律**(我们误差恒定于像素,角度误差∝1/f) | — | ✅ |
| 组合(互补性独立小节,不进对比表) | ours 内场 + AC 外场:单帧全盘 0.739° 超双方 | — | ✅;竞对独立性原则见 singleframe 存档 §5 |

## 5. 失败可从 loss 检测(GT-free 自检协议章)

文档:`docs/real_fisheye_stage2_report.md`(运动 gate、floor 签名、纯旋转段协议验证)
· consensus 协议与少帧规则:`docs/real_fisheye_fewframe_experiments.md`
· consensus≠accuracy 限界:`docs/oxford_spires_report.md`(§2.2 追加发现)
· 多 rig 分歧诊断:`docs/real_fisheye_fewframe_experiments.md` 实验 3 结论 3

| 检测器 | 机制 | 验证 | 状态 |
|---|---|---|---|
| 运动 gate | 旋转/视差比 ≲2 且视差 ≳0.01 rad,一次前向可算 | 真实+Replica 12 窗口 vs 7 窗口分界 | ✅ |
| 收敛损失 < GT floor | 假最优签名(碗被破坏) | trans 通道死亡场景全部命中(clip5600、单帧、DA3-336) | ✅ |
| 多初值 consensus | 曲线空间互差 <0.5° 才接受;分歧=免费警报 | N≥8 用低残差、N≤3 用 consensus;纯旋转段 rot 一致 0.063° vs trans 分歧 13.1° | ✅ |
| **已知限界(必须写)**:consensus 验证可重复性≠准确性 | Oxford rot 双初值收敛到同一个偏 2.2° 的点;wide200 单帧 12 run 一致 +2% 偏置 | 多 rig 分歧诊断可部分补(per-rig 过但 rig 间分歧=系统偏差警报) | ✅(限界本身已证实) |

## 6. 骨干可移植性与前向兼容(Pi3X → DA3)——已完成,`docs/backbone_da3_ablation.md`

| 点 | 结果 | 状态 |
|---|---|---|
| 信号非 Pi3X 特有 | DA3(504px 原生分辨率)标准 clip 全配方 **0.32/0.48°,consensus 0.16° 通过**,与 Pi3X(0.31/0.59°)**精度持平**;1D 两通道碗底均在 GT | ✅ |
| 通道结构是骨干属性 | Pi3X 主通道 trans、DA3 主通道 rot;GT-free 协议在两骨干下均正确工作(含正确报警副通道);**骨干消融须允许各自原生分辨率**(336px 错配曾造成"trans 通道死亡"假象) | ✅ |
| "骨干提升→标定提升" | **强命题不成立**:DA3 位姿基准胜 Pi3 44%,但标定未反超,且纯旋转极端 regime 不迁移(DA3 0.66/2.75° consensus 败 vs Pi3X 0.16–0.21° 过;低视差下 DA3 rot floor 翻倍)。**定稿措辞:harness 可移植、标准 regime 精度持平、随骨干生态演进;极端 regime 能力是骨干属性** | ✅(措辞已定) |
| 附带红利 | DA3 前向 2.5× 快(50 视图 2 s vs 5 s)——提速杠杆 | ✅ |

## 7. 下游传导(若页数允许,或压缩为一段)——`docs/real_calib_impact.md`

| 发现 | 数字 | 状态 |
|---|---|---|
| **修正版传导定律:下游代价由内场(θ≲65°)标定误差决定,不是全盘均值** | Replica 真值消融 8 变体按内场误差排序 → **所有下游指标(ATE/旋转/点云 acc+comp)零换位完全单调**;按全盘误差排序则乱序(两变体全盘 1.62° vs 1.63° 几乎相同,下游点云却差 3.7×:1.6 vs 5.9 cm) | ✅ |
| 量化斜率(Replica wide200,真值 GT,7 变体 0–19.5°) | ATE ≈ 1 cm floor + **1 cm/deg**;点云中位误差 ≈ 1.8 cm + **3.4 cm/deg(~0.5%/deg)** | ✅ |
| 真实 X5(pi3x_rig 下游管线,COLMAP 伪 GT 参照) | 点云最敏感 ~0.3%/deg(floor 0.36% → ours 0.56% → wrong(~5°) 1.4–1.7%;acc@1% 96.7%→87.7%→19–34%);旋转单调(0.10→0.49→0.90→1.8–2.4°);**平移 ATE 高度鲁棒**(5° 误标定仅 ≤1.7× floor,rig 平均抵消逐视图畸变) | ✅ |
| "免费区"分档 | 内场 ≲0.15° 免费(gt/colmap/ours 同档)→ ~1° 有感(acc@5cm 40%)→ ~2° 严重(12%) | ✅ |
| held-out 无过拟合;"网络偏好内参"强假设被否 | 不相交 clip 复现排序与量级(sim 1000–1975 / real 2000–2780);ours-ATE<gt 现象在 held-out 消失 | ✅ |
| **已知限界(必须写)**:ATE 单调性以 VO 管线健康为前提 | Oxford 稀疏帧率(0.7–1.3 Hz)+长序列下 3 场景仅 1 个复现单调(管线噪声掩盖标定信号);单调性是不变量,幅度场景依赖 | ✅ |

## 8. 缺口清单(按投稿优先级)

1. ⚠️ DA3 504px 全配方结果(在跑)→ 决定 §6 措辞档位;
2. ⚠️ 纯旋转第二段 + few-frame 第二 clip(核心 claim 的多序列统计);
3. 🟡 runtime 表(我们 ~2–5 min vs COLMAP 4 s / DroidCalib 30 s / AnyCalib 0.05 s)+ 提速讨论(DA3 前向 1 s/eval 是现成杠杆);
4. 🟡 §2(d) 控制变量版实验(同场景改 stride 扫共视度)——现证据为观察性;
5. (可选)MapAnything 第三骨干点,凑"标定精度 vs 骨干"趋势线。

## 9. 素材索引

方法+主结果:`real_fisheye_stage2_report.md` · COLMAP/少帧:`real_fisheye_fewframe_experiments.md`
· DroidCalib:`droidcalib_baseline.md` · AnyCalib:`anycalib_baseline.md` · 单帧存档:
`singleframe_anycalib_comparison.md` · Oxford:`oxford_spires_report.md` · Hilti:
`hilti_trimble_report.md` · 下游:`real_calib_impact.md` · 骨干:`outputs/backbone_da3/`
