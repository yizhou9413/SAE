# SAE 科研记录

更新至 2026-12-20（北京时间）｜[研究方案](../experiment_plan.md) · [目录索引及使用方法](../目录.md)

## 研究决策

- 用独立的 DINOv2 视觉特征和行为特征训练 TopK SAE，识别种子集覆盖缺口，在 navtrain 的训练日志内补样。保留 navtest 和 navhard_two_stage 作独立评测，分别使用 PDMS 和 EPDMS。
- 先复现 TransFuser，再验证 DiffusionDrive。重点检查 E4 可控删除、随机基线与等迭代预算。按最新候选池容量建议使用 10% 种子集和 15%、25%、50% 总预算，记录每次的样本 token、随机种子、代码版本和缓存路径。

## 数据来源和范围

- 主数据目录为项目根目录下 dataset/gac_sim/users/zhouyi/SAE（CPFS）。旧 OSS 的 nvisim_data 仅用于导入。WorldEngine 的缓存和仿真资产未用作 NAVSIM 原始数据。
- 两个规划器的 get_sensor_config 均选择索引 3，四帧历史中的当前帧。navtrain 只保留该帧八路相机和点云，行为历史从日志读取。test 与 navhard 按官方完整分卷准备。跳过 mini 和全量 trainval 传感器。
- 以 1 TB 规划空间。下载直连，按分卷校验并清理临时包。来源清单、代码摘取和状态保存在数据目录的 .transfer 下。

## 验证记录

- 已从 OSS 复用地图、trainval 元数据和 1,192 个传感器包。传感器包逐一核对 SHA-256，按官方 token 筛出 103,288 帧，约 304 GiB。地图四个城市的 GeoPackage 可读。抽查三路 1920 × 1080 图像及点云头成功。
- 权重来自 timm/resnet34.a1_in1k 和 facebook/dinov2-large，已按 HF 清单校验，分别读取到 218 和 439 个张量条目。

### 2026-12-20 数据验收

- 直接从 HF 镜像下载 73 项，共约 260.89 GB，含 test 日志、64 个 test 传感器分卷、3 个 navhard v2.2 包和两组模型文件。原 OSS 数据保持不变。主数据总计约 572 GiB。
- 按官方划分逐帧核对当前帧图像及点云文件，navtrain 103,288 帧、navtest 12,146 帧、navhard 450 个原始场景均通过。通过 scene_metadata.initial_token 关联 5,462 个合成场景，四帧八路相机路径均通过。结果在数据目录的 `.transfer/verified.json`。
- 限制：navhard 合成部分的 21,848 条点云引用没有对应文件。官方 OpenScene 清单中只列出已下载的三个包。E3 建议先用纯相机 LTF，不能直接把依赖点云的配置用于合成场景。现已同步更新实验计划的 E3 和训练预算。

## 早期环境与 100 条样本验证

- NAVSIM 固定在 `0a380a9063d7162ec93d0f51e9990ebac585f720`，nuPlan devkit 固定在 `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`，源码分别位于 `navsim/` 和 `nuplan-devkit/`。
- 当前 PPU Python 3.12 环境保留已有 PyTorch 2.8.0，NAVSIM 与 nuPlan 以 `--no-deps` 可编辑方式安装，补齐了可导入核心模块所需依赖。官方 Torch 2.0.1 组合没有强行降级。
- `scripts/env/check_navsim.py` 通过无副作用的 TransFuser 配置检查确认第 3 帧使用 `CAM_F0`、`CAM_L0`、`CAM_R0` 和当前点云。TransFuser 模型实例化仍需显式注入本地 ResNet 权重，避免 timm 访问外部 Hub。
- `scripts/env/smoke_transfuser.py` 已在当前 PPU 上用本地 ResNet 权重构建完整 TransFuser，参数量为 55,970,149，未触发外部权重下载。
- `scripts/features/extract_behavior.py` 从 `sample_next` 重建 4 秒自车轨迹，并导出最近 agent 的当前状态、未来中心位置和有效掩码。`scripts/features/extract_dinov2.py` 导出三路相机的 CLS 与 patch 均值特征，支持 `--limit` 小规模测试。
- 行为冒烟输出 `dataset/gac_sim/users/zhouyi/SAE/exp/features/behavior_smoke.npz`，包含 100 帧、8 步自车轨迹和 8 个 agent 槽位，未来 agent 位置有效率为 93.64%，数组无 NaN。
- DINOv2 冒烟输出 `dataset/gac_sim/users/zhouyi/SAE/exp/features/dinov2_smoke.npz`，包含 100 帧 × 3 相机 × 1024 维 CLS 与 patch 均值特征，使用 PPU 推理，数组均为有限值。

## 2026-12-20 合成点云和 E3

- 官方 [#152](https://github.com/autonomousvision/navsim/issues/152) 指明 navhard 不提供合成 LiDAR，推荐使用 Latent TransFuser，常规融合 TransFuser 在 v1.1 评测。metric cache 独立于传感器，重建它无法恢复点云。[#114](https://github.com/autonomousvision/navsim/issues/114) 再次确认，[#82](https://github.com/autonomousvision/navsim/issues/82) 区分了训练时可用 LiDAR 和评测时的输入条件。OpenScene 仓库清单快照位于 `exp/setup/openscene.json`。
- 合成位姿和动态目标改变后，原始点云的遮挡和可见区域不再对应。利用相机深度估计或有几何资产的渲染系统可生成伪点云，但会引入重建误差和额外模型变量。不能把原始帧直接套用、零填或生成数据称作真实合成视角观测。避开以测试标注构造输入造成的真值泄漏。
- 保留 v1.1 相机 + LiDAR TransFuser 的 E1、E4 和消融。E3 用同一套训练 token 和预算，单独训练相机 + 自车状态 LTF，在完整 navhard 两阶段评测。差异按同模型同协议报告，不能由这两张表推断同一融合模型的跨 benchmark 泛化。若不做 E3，则不主张两阶段收益。
- `exp/validation/ltf_input.json` 记录 8 个不同的合成视角。v2 设 `latent=True`，实际检查了场景无点云读入，仅有相机和自车状态两项输入，轨迹 [1,8,3] 为有限数。模型未完成规划训练，未运行 EPDMS。

## 2026-12-20 TransFuser 训练闭环

[详细复现与提交指南](../DLC训练.md)涵盖配置、命令、缓存、排错、DLC 预算与验收。以下路径相对个人数据根目录 SAE。

- v1.1 worktree 固定 `3e8291bfa89ff247231e0227778840cd0a036896`。v1 和 v2 所用 navtrain 与 navtest token 集一致。按 v1.1 官方训练脚本与训练日志划分取交集，85,109 条训练（978 个日志）、18,179 条验证（214 个日志），测试 12,146 条（136 个日志）。训练和验证清单与行为输出逐行相符。记录为 `exp/validation/tf_v11/full_split_audit.log`。
- DSW 单张 PPU-ZW810E，gacsim Python 3.12.16、Torch 2.8.0+ppu1.7.0.oe，37 个离线 wheel 修复 Hydra 等依赖。以 timm 的 local-dir 加载本地 ResNet34。Hydra 原入口已通过 `--cfg job`，实际执行的是封装官方 Agent、Lightning 模块和损失的项目训练脚本。没有更改两个 NAVSIM 版本和 nuPlan 源码。
- 首建 1,000 条训练和 64 条验证缓存共 1,057,008,462 字节，耗时 45.52 s，见 `exp/validation/tf_v11/cache.json`。按每条平均体积外推全量约 102.6 GB。正式任务用量仍要实测。最终版本按 seed 和 epoch 生成训练顺序，`exp/validation/tf_v11_repro/` 为最后的验证目录，不混用前一版的损失或 PDMS。
- 与原生 SceneLoader 当前帧全传感器对照，训练和验证各抽取 3 条，三路相机、点云、自车状态和四项监督共 7 类张量全部逐元素一致。nuPlan 地图行过滤出现过 invalid value encountered in cast 警告，另行读回全部 1,064 条缓存确认形状正确且数值有限。证据存放在 tf_v11_repro 的 official_comparison.json、cache_audit.json 与同名日志。
- 最终用训练清单前 1,000 个 token，验证前 64 条，FP32、batch 16、Adam、lr 0.0001、4 workers、seed 0。第一轮 63 步，训练 / 验证 loss 67.61308 / 67.44089，梯度范数 23.62685，首步最大权重变化约 0.0001，峰值显存分配 5,339 MiB，fit 12.23 s。读回 452 条 Adam 状态，续到 126 步，第二轮训练 / 验证 loss 49.32526 / 59.16934，fit 14.00 s。两轮检查点分别在 `train/checkpoints/last.ckpt` 和 `resume/checkpoints/last.ckpt`。
- `eval/navtest.csv` 与 `eval/pdms.json` 为第一轮第 63 步在前 8 个 navtest 样本的 v1.1 官方评分，均值 0.52767588，包含 2 条零分。这是按顺序取的调试样本，禁止作为论文结果、调参依据或全量模型的性能估计。正式基线、多卡、混合精度和中途恢复仍未验证。
- DLC 模板使用固定 PPU 池 `quota12j9udnxg6g`、工作空间 `212853`、每任务 1 卡 / 10 CPU / 100 GiB、python profile 和共享源码。09:14 的资源查询显示 0 张空闲卡。个人代码占 23.15 GB，数据占 684.89 GB。首份清单误将 unverified 放在任务内部，已改到顶层，检查与训练清单均经本地解析。DSW 通过真实外层脚本验证了 `exp/validation/dlc_wrapper/attempt-E5SNuplu` 的输出、日志与零退出码。`tf_v11_repro/verified.log` 记录验收结果。远端未提交。
- 09:55 已完成[环境检查批次预览](../../gacsim-dlc-batch-submit/chat/20261220-092040/tf-check-20261220-095542/batch.json)。review 与 prepare 一致，状态 pending，JobId 为空，无运行记录。资源池仍为 0 空闲卡。远端需先实测 Python、驱动、Git 和挂载权限，再独立审阅 1k 训练批次。


## 2026-12-20 全量行为 v2 与 SAE 输入

`exp/features/behavior_v2.npz` 约 81 MiB，按日志名、帧顺序保留 103,288 个 token。配套 `behavior_v2.json` 保存名称、单位、设置及统计，`behavior_v2.verified.json` 保存全量核验和参考误差。`behavior_v2.{train,val}.tokens.txt` 与相应的 `.dedup.tokens.txt` 可供审计。旧的严格 2 秒清单只保留作历史对照。

| 字段 | 定义与有效性 |
| --- | --- |
| `ego_state`、`ego_features` | 当前自车局部速度和加速度。未来 8 步位置以当前后轴为原点，方向为相对 yaw，速度取模长，纵横加速度取各步车体系数值。航向差折回 ±π，变化率除实际间隔，曲率用航向差除相邻位置距离近似。位移不足 0.25 m 时屏蔽曲率 |
| `ego_mask`、`dt_seconds`、`curvature_mask` | 标称 0.5 s，允许 ±0.1 s。sample_next、日志或时间间隔异常立即停止，缺失项填零并带掩码。保留原训练清单，官方规划器监督维持官方构造逻辑 |
| `agent_features`、`agent_type_ids` | 最近 8 个动态类别目标（包括静止车辆），距离相同按 track token 排序。当前中心、速度、长度、宽度、相对速度、朝向。相对速度为目标速度减自车速度。类型 ID 0 为空，1 车辆、2 行人、3 自行车、4 预留摩托车 |
| `agent_future_xy` | 用 track token 关联，每步目标中心转到当前自车坐标系。用 `agent_mask`、`agent_velocity_mask` 和 `agent_future_mask` 标出目标、速度和各步位置是否可用 |
| `static_counts` | 30 m 内锥桶、路障、施工标志和其他静态物体分别计数，不占动态槽位 |
| `lead_features`、`lead_mask` | 从全部车辆中选局部前方、横向 ±1.8 m、方向差不超过 45° 且纵向中心最近者。车距扣除后轴到车头 4.049 m 和目标纵向投影半长，下限 0。接近速度为自车减前车纵向速度，超过 0.1 m/s 才计算 TTC。几何代理在弯道和并线时可能失准，不能作为车道级真值或官方 PDM TTC |

- 102,608 条未来轨迹完整。680 条断链涉及 678 个 1 s、2 个 1.5 s 的间隔观测，训练 582 条、验证 98 条，其中 79 和 12 条分别无有效未来步。共 769,438 个有效参与者槽位、5,704,347 个未来位置，当前有效槽无速度缺失。47,548 条有同向前车，33,974 条有效 TTC（训练 29,774、验证 4,200）。
- 从时间戳计算同日志至少 2 s 的间隔，`dedup_mask` 对应训练 25,008 条、验证 5,270 条。训练去重约 29.38%，无法达到预定的 30% 和 50% 总预算。后续建议使用下文的共享候选池，验证集对照固定为原始日志划分。
- [预处理](../scripts/features/prepare_behavior.py)写出 `behavior_sae.npz` 和 `behavior_sae.json`。矩阵为 103,288 × 406 的 float32，包含 275 个连续列和 131 个二值列。航向转为 sin 和 cos，前车间距、TTC、静态计数经 log1p 变换，参与者使用相对速度和相对当前中心的未来位移。按列仅从有效训练观测拟合均值和总体标准差，标准化后无效位置填零。保留类型和有效性位。`active_columns` 由训练行决定，排除 8 个恒零的摩托车列，得到 398 个有效输入维度。没有对稀有大值进行裁剪。
- 通过 5 项单测、全量 token / 掩码 / 数值 / 分区和标准化校验。与已有 DINOv2 前 100 条逐项对齐。覆盖所有断链和均匀抽样，717 个有可比较未来步的样本与 NAVSIM 原生轨迹核对，最大绝对偏差 x 为 1.90e-6 m、y 为 4.17e-7 m、yaw 为 5.08e-8 rad。矩阵保留原始输入 SHA-256 供追溯。
- 未来轨迹和目标标注仅服务于离线选样及分析，模型推理不接收未来信息。当前 SAE 尚未训练。使用未来标签的信息成本须在论文中披露，行为分支不宜主张纯无标注筛选。

按列掩码读取行为输入。对齐视觉分支时仍应检查 token、日志和帧号，不能仅按数组长度推断。

```python
import os
from pathlib import Path
import numpy as np

with np.load(Path(os.environ["NAVSIM_EXP_ROOT"]) / "features/behavior_sae.npz", allow_pickle=False) as d:
    x = d["x"][:, d["active_columns"]]
    x_train, x_val = x[d["train_mask"]], x[d["val_mask"]]
    train_tokens = d["tokens"][d["train_mask"]]
assert x_train.shape == (85109, 398) and x_val.shape == (18179, 398)
```


## 2026-12-20 时间去重、公平对照和 E4 可行性复核

- [统计入口](../scripts/selection/audit_pools.py)和[推荐配置](../configs/selection.json)已更新。`exp/validation/selection_audit.json` 仅含汇总和摘要。尚未生成任何新的训练种子、方法选样或删除清单。
- 按各日志实际微秒差，0.5 / 1 / 1.5 / 2 s 的严格训练容量为 63,798 / 39,419 / 30,169 / 25,008，严格验证容量为 13,300 / 8,270 / 6,373 / 5,270。2 s 与历史掩码逐行一致。为避免 2 Hz 时钟抖动误删，采用统一 10 ms 容差后的训练容量为 85,109 / 46,623 / 33,604 / 27,283，验证容量为 18,179 / 9,919 / 7,143 / 5,757。四档训练实际最小间隔为 0.492218 / 0.995696 / 1.493752 / 1.991853 秒。验证集不按该规则删行。
- 以全量训练 85,109 为分母，建议 15%、25%、50% 对应 2、1、0.5 秒。池与总预算之比约 2.14 / 2.19 / 2.00。将来在 26,333 条共同交集内按三次重复分别抽 8,511 条共用种子。候选数与需补数量之比为 4.41 / 2.99 / 2.25。使用相同候选的随机和均匀时间下采样基线已实现。25% 另做有无去重配对实验。详见[方案](../experiment_plan.md)。
- 验证占 17.60%，按日志划分。遍历了所有 1,192 个日志的 map_location、log_token 和 log_name。训练与验证在日志名、日志 token 和采集记录前缀上均无交集。按日志比例固定 4,000 条调参子集，覆盖 214 个验证日志。官方加载器重新计算顺序哈希与配置一致。新 `val-pdms` 入口在 DSW 用已有第 63 步模型打分 4 条，复跑 CSV 一致，均值 0.53214 只用于检查。完整 4,000 条尚未打分。
- Singapore 在训练 5,214 条、验证 6,616 条、固定调参子集 1,455 条。E4 主类别优先选城市，天气拟用独立冻结 CLIP 和人工盲审，尚未标注。禁止目标标签或 CLIP 得分参与选样。施工和无保护左转降为去掉直接特征后的消融。
- 根据城市中心、时间戳与 NOAA 太阳高度近似，训练 1,717 条低于地平线，来自 Las Vegas 的 6 个日志、4 段采集记录，验证为 0。各日志取最低太阳高度的一帧组成 `exp/validation/e4_low_sun.jpg`，可见暮光、人工照明和遮挡。估算低于或等于 −6° 时两侧均为 0，城市中心近似不能替代图像标注。当前夜间只适合探索性诊断，需要同城匹配和独立采集记录。
- 旧 DINOv2 预处理先将短边缩至 256，再裁剪中心 224 × 224。现改为等比双三次缩放，非标准比例补边，禁用二次缩放和中心裁剪。三个相机输入均为 448 × 252，每路 576 个 patch。`exp/features/dinov2_448x252_smoke.npz` 的 100 条 PPU 冒烟通过，CLS 和 patch 均值均为 [100,3,1024]、有限值，与行为数据的 token、日志名和帧序完全对齐。全量视觉特征未提取。
