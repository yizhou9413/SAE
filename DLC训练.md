# TransFuser 单卡训练和 DLC 复现实验

2026-12-20，北京时间。项目根目录为 `/mnt/data/pre-research/users/gac_zhouyi/SAE`。运行约定见[个人 DLC 指南](../DLC使用指南.md)和[提交工具说明](../gacsim-dlc-batch-submit/SKILL.md)。

**当前结论**　DSW 已用真实数据打通 NAVSIM v1.1 特征缓存、训练、验证、断点续训和 navtest PDMS。DLC 环境检查只做批次预览，未创建任务。远端镜像、队列调度、挂载和写权限仍需实测。后续训练先在 DLC 检查环境，再跑 1k，最后启动正式基线。

## 1. 复现边界与固定版本

| 项目 | 本次配置 |
| --- | --- |
| v1 训练 / PDMS | [navsim-v1/](navsim-v1/) 独立 Git worktree，origin/v1.1 的 `3e8291bfa89ff247231e0227778840cd0a036896` |
| v2 / navhard | [navsim/](navsim/) 的 `0a380a9063d7162ec93d0f51e9990ebac585f720`。此处仅测过 LTF 输入和前向 |
| nuPlan | [nuplan-devkit/](nuplan-devkit/) 的 `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`，地图 `nuplan-maps-v1.0` |
| DSW 单卡 | PPU-ZW810E，经 PyTorch 的 `cuda` 接口运行。Python 3.12.16，Torch 2.8.0+ppu1.7.0.oe，torchvision 0.23.0+ppu1.7.0.ce |
| Python 依赖 | Hydra 1.3.2、OmegaConf 2.3.0、Lightning 2.2.1、timm 1.0.32、NumPy 1.26.4。见 [37 项依赖](configs/requirements-ppu.txt)和 [wheel 校验和](configs/ppu-wheels.sha256) |
| 图像权重 | `weights/resnet34.a1_in1k/` 中的配置与权重。SHA-256 为 `829a220f9529d2b1ffdc8719d3273463001e0daf411eaf1916865d9db62c0ed2`，通过 timm 的 `local-dir:` 加载，并比对第一层张量 |
| 本次参数 | 单设备、FP32、Adam、lr 0.0001、batch 16、4 个数据进程、seed 0、每轮验证、每轮更新 last.ckpt |

[入口脚本](scripts/training/run.sh)使用 `/root/miniforge3/envs/gacsim/bin/python`，可用 `PYTHON_BIN` 指定同类镜像里的解释器。开发机的 `/usr/local/bin/python` 用于行为特征和 v2 检查，个人 `.dlc-venv` 只用于提交工具。DLC 作业不继承 DSW 的环境。

原环境 Hydra 1.2.0 与 Python 3.12 不兼容。入口先检查解释器和 PPU，再验证共享 wheel，离线安装到任务独占的临时目录，退出清理。配置 `HF_HUB_OFFLINE=1` 和三个数学库线程数为 1，不替换镜像的 Torch。`--no-deps` 依赖镜像已包含其他基础包，远端须用 `check` 验证。`PYTHONPATH` 显式优先加载离线包、v1.1 源、nuPlan 和本项目。v1 的 worktree 引用 `navsim/.git`，两个目录均要随 CPFS 挂载，且需可执行 Git。

[训练程序](scripts/training/transfuser.py)调用官方 `TransfuserAgent`、`AgentLightningModule`、特征与监督构造、损失和 Adam。[数据程序](scripts/training/data.py)按官方规则筛选和缓存。v1.1 默认声明所有当前传感器，但实际特征构造只消费帧 3 的 CAM_L0、CAM_F0、CAM_R0、LiDAR 和自车状态。这里仅读取这些输入。官方 `run_training.py --cfg job` 已验证能解析配置，实际训练由项目入口驱动。相对[官方默认值](navsim-v1/navsim/planning/script/config/training/default_training.yaml)，本次使用单卡、batch 16、FP32 和短训练，替换了可视化回调和日志器。批量 64、100 轮、16 位混合精度和 DDP 尚未验证。不能据此声明完成了官方全量复现。

## 2. 数据划分和缓存

`navtrain` 当前帧传感器共 103,288 份。按[官方训练实现](navsim-v1/navsim/planning/script/run_training.py)将场景过滤器与[日志划分](navsim-v1/navsim/planning/script/config/training/default_train_val_test_log_split.yaml)取交集。每个样本在日志中使用 4 个历史帧（含当前帧）和 10 个后续帧，预测未来 4 秒共 8 步。保留路线过滤。训练、验证按日志隔离。

| 角色 | 日志数 | 样本数 | 用途 |
| --- | ---: | ---: | --- |
| train | 978 | 85,109 | SAE 拟合、选样和规划器训练，预算分母 |
| val | 214 | 18,179 | 固定验证集，不参与特征统计的拟合或选样 |
| navtest | 136 | 12,146 | v1.1 PDMS。8 条调试子集只用于检查代码 |

`--train-tokens` 读取一行一个 token 的文本。必须非空、无重复、全部属于训练日志。按日志名和帧序恢复稳定顺序，`split.json` 记录实际的日志名、帧位置和 token。该参数和 `--train-size` 互斥。`--train-size 0`、`--val-size 0`、`--test-size 0` 分别展开各自的全部样本。训练和 navtest 冒烟取前 N 条，带有日志偏差。调参用下文单独的 val-pdms 命令。正式随机基线须预先生成随机清单并保存种子。

- 共用 `$NAVSIM_EXP_ROOT/cache/transfuser-v1.1/<log>/<token>/` 的 `transfuser_feature.gz` 和 `transfuser_target.gz`。按需补齐，采用同目录唯一临时文件和原子替换。缓存命中检查存在性与非空，损坏文件会在读取时报错。换数据、代码、分辨率或监督定义时用 `--cache` 指定新根目录。
- 评测使用 `$NAVSIM_EXP_ROOT/cache/metric-v1.1/`。首次需要地图和测试日志。采用官方 `MetricCacheProcessor`、`PDMSimulator`、`PDMScorer` 和 `pdm_score`，[40 步、0.1 s 间隔的评分配置](navsim-v1/navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml)。逐例打分，保留零分。未测完整 navtest 的吞吐，不要让多个任务同时首次构造相同的 metric cache。
- 输入原始数据、模型、wheel 和共享缓存位于 `/mnt/data/pre-research/dataset/gac_sim/users/zhouyi/SAE` 下。DLC 每次运行的模型和日志单独写入个人数据目录的 `dlc_runs/`。

### 固定调参集与城市统计

`val-pdms` 从官方训练划分中的 214 个验证日志读取数据，默认按日志比例取 4,000 条，固定种子及顺序摘要见 [selection.json](configs/selection.json)。该种子与训练的 `--seed` 分开。程序按全量验证日志独立重算并核对 4,000 条的摘要，仅为实际评分行创建 `exp/cache/metric-v1.1-val/`。全验证集仍有 18,179 条。训练命令的 `--val-size` 控制训练时的 loss 验证数量，不能用它代替 PDMS。测试集仍单独用 `eval --test-size 0`。

将下列命令写入独立的 DLC 任务，替换已验收模型的绝对路径。调参时每个方法和每个种子都复用同一子集。正式论文的 navtest 分数不参与调参。DLC 清单不传 `--output`，本地验证时需传空目录。

```bash
bash scripts/training/run.sh val-pdms --val-size 4000 --checkpoint /实际上游目录/output/checkpoints/last.ckpt
```

输出 `navtrain_val.csv` 和 `pdms.json`，包含 cohort_sha256、分城市数量和均分，逐例保留零分。运行 `python3 scripts/training/verify_run.py "$ATTEMPT"` 检查业务状态、实际数量、摘要和分数。完整验证可显式传 `--val-size 0`。开发机仅用 4 条做评分和复跑，未执行完整 4,000 条，不能据此给出调参结论。旧 navtest 的 CSV 没有 city 列，验收程序兼容旧文件。

本轮改变了共享训练入口与配置。原 DLC 检查预览仍是历史记录，尚未运行。下次创建任务前对当前代码重新准备和审阅。旧版 `tf_v11_repro` 结果中的文件哈希对应当时版本。

## 3. 精确重放开发机验证

下面是本次验证的等价命令。在同一个 Bash 终端执行。用新目录保留现有证据。后续 DLC 按第 5 节把每个阶段拆成独立任务。

```bash
set -eo pipefail
cd /mnt/data/pre-research/users/gac_zhouyi/SAE
source configs/data_env.sh
unset DLC_OUTPUT_DIR
D=$(mktemp -d "$NAVSIM_EXP_ROOT/validation/replay.XXXXXXXX")
head -n 1000 "$NAVSIM_EXP_ROOT/features/behavior_v2.train.tokens.txt" > "$D/train.tokens.txt"
run=(bash scripts/training/run.sh)
common=(--train-tokens "$D/train.tokens.txt" --val-size 64 --workers 4 --batch-size 16 --lr 0.0001 --seed 0 --precision 32-true)

"${run[@]}" check --output "$D/check" 2>&1 | tee "$D/check.log"
"${run[@]}" cache "${common[@]}" --output "$D/cache" 2>&1 | tee "$D/cache.log"
"${run[@]}" train "${common[@]}" --epochs 1 --output "$D/train" 2>&1 | tee "$D/train.log"
CKPT="$D/train/checkpoints/last.ckpt"
"${run[@]}" train "${common[@]}" --epochs 2 --checkpoint "$CKPT" --output "$D/resume" 2>&1 | tee "$D/resume.log"
"${run[@]}" eval --checkpoint "$CKPT" --test-size 8 --output "$D/eval" 2>&1 | tee "$D/eval.log"
cat "$D/check/check.json" "$D/cache/cache.json" "$D/train/train.json" "$D/resume/train.json" "$D/eval/pdms.json"
```

- `check` 会读一个真实训练场景、地图和监督，执行前向与损失计算，并导入评测模块。`train` 会自动补齐缓存，上面的 `cache` 可单独用于估算或提前构建。
- 恢复时 `--epochs 2` 表示从第一轮结束续到总计两轮。每次用新的输出目录。必须保持训练和验证清单、batch、seed、lr 和精度相同，加载检查点时校验 `split.json` 摘要。单副本采样器以种子和轮次决定顺序。仅验证了整轮边界恢复，未验证中途恢复或逐位一致性。输入只使用受信的本项目 checkpoint 和缓存。
- 默认 `--max-steps -1` 按整轮运行。等步数实验还需要核对总步数、验证是否触发和末尾 checkpoint，不能用缩短轮次直接推算。`--precision 16-mixed` 和 `bf16-mixed` 是可选项，使用前单独验收数值和性能。
- 示例评测对准第一轮的第 63 步。评测第二轮应改用 `$D/resume/checkpoints/last.ckpt`，并指定另一个空输出目录。论文主表使用 `--test-size 0`。批量作业用完整路径，避免把其他任务的相对路径当作本次输入。

## 4. 实测结果和核对依据

固定记录位于 `$NAVSIM_EXP_ROOT/validation/tf_v11_repro/`。首建缓存、官方 Hydra 配置展开及训练日志划分核验在相邻的 `tf_v11/`。早期实验使用的 shuffle 顺序不同，下面只引用最终版本的训练数值。

| 阶段 | 核验结果 |
| --- | --- |
| 单例检查 | token `1aa44d46e4ab5bc7`，轨迹 [1,8,3]，BEV [1,7,128,256]，loss 59.30061 |
| 首建缓存 | `tf_v11/cache.json` 共 1,064 条，新建 1,064 条，1,057,008,462 字节，45.52 s。最终版本首轮复用全部条目，检查用时 0.76 s |
| 第一轮 | 1,000 训练 + 64 验证，步数 0 → 63，训练 / 验证 loss 67.61308 / 67.44089。轨迹头首步梯度范数 23.62685，参数最大变化 0.000100002。fit 12.23 s，峰值已分配显存 5,339 MiB |
| 第二轮 | 恢复 452 条 Adam 状态，63 → 126，训练 / 验证 loss 49.32526 / 59.16934。fit 14.00 s，峰值 5,340 MiB。每轮恰好消费 1,000 条，最后一批 8 条 |
| navtest 冒烟 | 第一轮 checkpoint 的 SHA-256 为 `fbe238fb8139fc6cb39292e504fc71c2f1e78b7d051b130ceea646cc0cc63b1d`。8 条 PDMS 均值 0.52767588，含两条零分，仅用于验证数据流和评分 |

另外核查了三路相机输入与官方默认加载的差异。使用 v1.1 原生 SceneLoader 加载第 3 帧全部八相机和 LiDAR，从训练、验证的首项、中点和末项各取 3 条。6 条的相机、点云、自车状态、轨迹、目标状态、目标标签和 BEV 标签均与项目缓存逐元素完全相等。nuPlan 地图筛选时出现过整数转换警告。单独读回全部 1,064 条缓存，七项张量形状一致且全部数值有限。原始记录见 `official_comparison.log`、`official_comparison.json`、`cache_audit.json`。该抽查只覆盖本次小样本。

表中的训练耗时只统计 Lightning 的 fit 阶段，包含验证和保存，不含排队、离线安装、日志扫描或首次特征构建。不同节点、缓存冷热和 I/O 会改变结果。单一小样本损失不能反映模型泛化性能。

| 输出目录内文件 | 检查要求 |
| --- | --- |
| `environment.json` | Python、包版本、PPU、两个 devkit 提交、参数、入口 / 配置文件 / 权重摘要。加载 checkpoint 时另有其哈希 |
| `check.json` | 真实 token、有限 loss、前向形状。只有环境文件不能算通过 |
| `split.json`、`cache.json` | 训练及验证样本、超参数、检查总数、新建数、字节数和秒数 |
| `metrics/version_0/metrics.csv`、`train.json` | 检查每轮训练和验证值、实际步数、样本数、梯度与更新、峰值显存、checkpoint 摘要 |
| `checkpoints/last.ckpt` | 每个训练任务约 642 MiB，含 Adam。只保留该任务的最后一份，续训通过新目录保存新的 last |
| `navtest.csv`、`pdms.json` | 逐 token 分项、均值、样本数、模型步数和 checkpoint 摘要。正式结果应为 12,146 行数据，摘要与预定模型相符 |

## 5. 从 DSW 预览、审阅和提交 DLC

### 本次准备好的检查批次

2026-12-20 09:55 完成 prepare、review 和 status。检查清单用的是 [check-v2.json](../gacsim-dlc-batch-submit/chat/20261220-092040/check-v2.json)，旧 check.json 有字段错误，勿用。此次 prepare 约 20 分钟，审阅结果和 prepare 输出一致。状态为 pending，JobId 为空，运行尝试为 0。本次只预览环境检查，训练清单已通过本地解析，尚未提交任一作业。

- [本批全部配置和外层命令](../gacsim-dlc-batch-submit/chat/20261220-092040/tf-check-20261220-095542/batch.json)及[实际入口](../gacsim-dlc-batch-submit/chat/20261220-092040/tf-check-20261220-095542/task-001/run.sh)。入口摘要为 `964908382f9619509f7c98be9f21714871752d29e94e2f8a639e9cb838d3a320`。
- 当时的 review_sha256 为 `f07173fa741468bdd48b42577920fde951661066a988bf435a677e2fdcde9603`。它用于追溯当前预览，尚未获得提交确认。再次操作前重新核对配置与共享源码。
- 运行目录前缀为 `/mnt/data/pre-research/dataset/gac_sim/users/zhouyi/dlc_runs/20261220-092040/tf-check-20261220-095542/task-001/`。实际运行后才会出现 `attempt-*/run.log`、`status.json`、`output/check.json` 和 `output/environment.json`。
- 预览、状态和资源查询记录在 `$NAVSIM_EXP_ROOT/setup/` 的 `prepare-v2.log`、`review.log`、`status.log` 和 `resources.log`，旧 `prepare.log` 留存首轮字段错误。09:55 再查仍为 0 张空闲卡。

查看现有批次只需下列命令，无需重新扫描数据或创建会话。

```bash
SKILL=/mnt/data/pre-research/users/gac_zhouyi/gacsim-dlc-batch-submit
DLC="$SKILL/dlc"
CHAT="$SKILL/chat/20261220-092040"
BATCH="$CHAT/tf-check-20261220-095542"
"$DLC" review "$BATCH"
"$DLC" status "$BATCH"
```

### 5.1 提交前核对

每个会话只执行一次 `new-chat`，在同一对话中复用既有 `CHAT`。本次会话为 `/mnt/data/pre-research/users/gac_zhouyi/gacsim-dlc-batch-submit/chat/20261220-092040`。新会话可执行下列命令。`storage`、`prepare` 和 `submit` 各自扫描个人目录，CPFS 的小文件较多，一次可能需要约 20 分钟。

```bash
cd /mnt/data/pre-research/users/gac_zhouyi/SAE
source configs/data_env.sh
CODE=/mnt/data/pre-research/users/gac_zhouyi
DATA=/mnt/data/pre-research/dataset/gac_sim/users/zhouyi
SKILL="$CODE/gacsim-dlc-batch-submit"
DLC="$SKILL/dlc"
"$DLC" resources
"$DLC" storage
CHAT=$("$DLC" new-chat | python3 -c 'import json,sys; print(json.load(sys.stdin)["chat_directory"])')
cp configs/dlc-check.json "$CHAT/check-v2.json"
cp configs/dlc-train.json "$CHAT/train.json"
"$DLC" prepare "$CHAT/check-v2.json" --batch-dir "$CHAT/tf-check"
```

清单置于会话目录直属层级。`unverified` 与 `expected_output_gb` 都放在清单顶层，放进 `tasks[0]` 会触发 `Unknown task fields`。两个模板使用 `profile=python`。工具只冻结切换目录和启动命令，排队时工作区脚本、配置、两个 devkit 及 CPFS 依赖仍可能变化。正式实验在排队期间固定项目代码、选样清单和 wheel，记录 `environment.json` 和 `split.json`，遇到版本变化重新审阅。若用独立 Git 项目快照另需核对 worktree 路径、配置和 wheel 清单是否完整。

| 本次核对项 | 值 |
| --- | --- |
| 环境检查 | [dlc-check.json](configs/dlc-check.json)，`zhouyi_sae_tf_v11_check`，预计新增 2 GB，`bash scripts/training/run.sh check` |
| 小样本训练 | [dlc-train.json](configs/dlc-train.json)，`zhouyi_sae_tf_v11_1k_seed0`，预计新增 5 GB，独立批次。仅在远端环境检查成功后准备 |
| 地域、空间、资源池 | `cn-wulanchabu`，`212853`，`quota12j9udnxg6g`。以当前工具为准。12 月 20 日 09:14 查询 Ready，64 卡中已分配 64，剩 0 卡、96 CPU、800 GiB 主机内存。提交前重查，可能排队 |
| 作业与节点 | PyTorchJob，PUBLIC，优先级 9，单 Worker、1 PPU、10 CPU、100 GiB 主机内存，共享内存上限 100 GiB。默认 PPU 调度，无固定节点。代码 `devices=1`，加卡不会启用 DDP |
| 镜像 | `acr-zhijia-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/base/gac-3dgs:gac-sim-ppu-v3` |
| 存储与网络 | CPFS `/mnt/data/`，原 OSS `/mnt/gac_sim/`。沿用 [python 模板](../gacsim-dlc-batch-submit/references/task-profiles/python.json)的 VPC、安全组、交换机和四段扩展 CIDR。训练读写 CPFS，不依赖在线下载 |
| Settings | 启用 RDMA，禁止超卖，保留时间 0 分钟。AllocateAllRDMADevices、AllowUnschedulableNodes、DisableEcsStockCheck、EnableDSWDev、EnableErrorMonitoringInAIMaster、EnableOssAppend、EnableSanityCheck、EnableTideResource 均为 false，Tags 为空 |

本次 `storage` 返回个人代码占 23.15 / 50 GB，数据占 684.89 / 1,000 GB，约余 315.11 GB。按 1,064 条实测推算 103,288 条特征缓存约 102.6 GB，不含目录开销、metric cache 和后续实验。全量首次训练切勿沿用 5 GB 小样本预算。按实际已有缓存、需新建的样本、日志、临时文件、检查点及并行任务合计预留空间。首次全量可先单独构建缓存，按实际占用调整后续批次。

### 5.2 审阅和提交

将 `BATCH` 设为 prepare 输出的实际 `batch_directory`，带自动时间后缀。审阅任务名、工作空间、资源池、镜像、资源、节点策略、挂载、VPC、Settings、命令和每个 `run_root`。检查 `task-001/run.sh` 及未验证项。用 DSW 角色鉴权，禁止把凭据放入 PUBLIC 任务命令和日志。

```bash
BATCH='替换为 prepare 返回的 batch_directory'
"$DLC" review "$BATCH"
"$DLC" status "$BATCH"
cat "$BATCH/task-001/run.sh"
```

以下操作会创建真实任务。只有展示本批全部最终配置并获得明确确认后才执行。确认摘要绑定批次与状态，配置或状态变化后重新审阅。

```bash
SHA='替换为已获确认的 review_sha256'
"$DLC" submit "$BATCH" --confirmed-sha256 "$SHA"
"$DLC" status "$BATCH"
cat "$BATCH/state.json"
```

创建后立即核对 GetJob 和 JobId。遇到 `unknown`、`submitting` 或 `verification_failed`，先核实云上记录，避免重复创建。`pending` 表示仍是本地待提交状态。环境检查通过后再准备 1k 训练，按同样的独立审阅、确认、提交、验收顺序推进。

```bash
"$DLC" prepare "$CHAT/train.json" --batch-dir "$CHAT/tf-train"
```

### 5.3 日志和业务验收

`run_task.sh` 依次校验入口、切换到项目根目录并执行命令。每次创建 `$DATA/dlc_runs/<会话>/<批次>/task-001/attempt-XXXXXXXX/`，其下保存 `run.log`、`status.json` 和 `output/`。项目入口自动使用 `$DLC_OUTPUT_DIR`，DLC 清单不要再传 `--output`。平台 Succeeded 时仍要看 `status.json`，包装层在记录业务失败后也可能正常退出。

```bash
"$DLC" status "$BATCH"
ATTEMPT='替换为 status 返回的 run.log 所在 attempt 目录'
tail -n 80 "$ATTEMPT/run.log"
cat "$ATTEMPT/status.json"
python3 scripts/training/verify_run.py "$ATTEMPT"
```

[验收脚本](scripts/training/verify_run.py)用标准库检查 `succeed`、业务退出码和 tee 退出码均为 0、日志非空、对应阶段的产物、训练步数、checkpoint 实际哈希或 PDMS 统计。还需人工核对实际清单、预期版本和目标模型。仅在无 DLC 包装的 DSW 调试目录加 `--local`。没有 attempt 或还没有状态文件时，查看云端排队、容器启动和挂载情况。不要在验收前启动依赖任务。

本地用真实 [run_task.sh](../gacsim-dlc-batch-submit/scripts/run_task.sh) 执行了检查模板。结果保存在 `$NAVSIM_EXP_ROOT/validation/dlc_wrapper/attempt-E5SNuplu/`，`result=succeed`，两个退出码均为 0，验证前向结果与直接运行相同。此测试只覆盖 DSW 上的脚本和输出约定。


## 6. 后续实验如何改清单

从 `configs/dlc-train.json` 复制新的清单，改动任务名、命令、整批新增空间和未验证项后再 prepare。每个命令独立运行，训练、续训和打分存在先后依赖，不要一次并发提交。工作目录固定为项目根目录，跨作业参数均填 CPFS 绝对路径。

| 目的 | 清单的 command 字段 |
| --- | --- |
| 全量建缓存 | `bash scripts/training/run.sh cache --train-size 0 --val-size 0 --workers 4` |
| 复现 1k 首轮 | `bash scripts/training/run.sh train --train-size 1000 --val-size 64 --batch-size 16 --epochs 1 --seed 0 --workers 4 --precision 32-true` |
| 相同 1k 续到第 2 轮 | `bash scripts/training/run.sh train --train-size 1000 --val-size 64 --batch-size 16 --epochs 2 --seed 0 --checkpoint /实际上游目录/output/checkpoints/last.ckpt` |
| 指定选样清单 | `bash scripts/training/run.sh train --train-tokens /实际清单路径/selected.tokens.txt --val-size 0 --batch-size 16 --epochs 1 --seed 0` |
| 全量验证一次训练轮次 | `bash scripts/training/run.sh train --train-size 0 --val-size 0 --batch-size 16 --epochs 1 --seed 0` |
| 调参验证 | `bash scripts/training/run.sh val-pdms --val-size 4000 --checkpoint /实际上游目录/output/checkpoints/last.ckpt` |
| 评测已验收的模型 | `bash scripts/training/run.sh eval --test-size 0 --checkpoint /实际上游目录/output/checkpoints/last.ckpt` |

这里的 1 轮只用于检查吞吐与稳定性。正式基线先固定训练轮数、精度、有效批量、种子和模型选择规则，再对各预算复用。保留训练清单、验证清单、源代码和依赖摘要、作业 ID、日志和结果。当前不支持多卡训练，若有多张卡可按独立单卡作业并行，先共用预建缓存。对照实验避免在 navtest 选择模型或调整阈值。

## 7. 重建离线依赖与排查

优先使用现有 wheel。在 DSW 从项目根目录校验，缺失时才在独立目录重建。重建需能访问可信软件源，已有镜像兼容 Linux x86_64 和 Python 3.12。`antlr4-python3-runtime` 是从源包构建的，重构时打包时间等因素可能导致摘要不同。

```bash
source configs/data_env.sh
PY=/root/miniforge3/envs/gacsim/bin/python
CHECKSUMS="$PWD/configs/ppu-wheels.sha256"
(cd "$NAVSIM_EXP_ROOT/setup/wheels" && sha256sum -c --quiet "$CHECKSUMS")
```

```bash
NEW=$(mktemp -d "$NAVSIM_EXP_ROOT/setup/rebuild.XXXXXXXX")
"$PY" -m pip wheel --no-deps -r configs/requirements-ppu.txt --wheel-dir "$NEW"
(cd "$NEW" && export LC_ALL=C && sha256sum -- *.whl > candidate.sha256)
diff -u "$CHECKSUMS" "$NEW/candidate.sha256"
```

上面的重建只生成候选目录。若摘要变化，先核实来源、版本和平台，在隔离环境重验。避免在排队或运行中替换共享文件。入口要求 `setup/wheels/` 和校验清单匹配。源码 worktree 缺失时，确认原仓库包含该提交，再在项目根目录按需执行 `git -C navsim worktree add --detach ../navsim-v1 3e8291bfa89ff247231e0227778840cd0a036896`。

| 症状 | 首先核实 |
| --- | --- |
| PPU 不可见或导入失败 | 查看 run.log 首行解释器、Torch、驱动与镜像架构，核对 Python 3.12、pip、git、临时目录空间及 CPFS 读权限。不要用通用 Torch wheel 覆盖 PPU 版本 |
| Hydra 数据类 / NumPy ABI 报错 | 从 `run.sh` 进入，检查离线依赖覆盖层和包版本，避免在外层提前导入另一版 NAVSIM |
| 找不到模型或发生网络访问 | 核实权重目录、config.json、.transfer/done 中的下载记录、timm 版本和 `HF_HUB_OFFLINE` |
| 缓存读取报错 | 对照错误的 log / token 和传感器，先用新 `--cache` 根目录小规模复现。切勿删除共享原始数据 |
| 输出目录非空、断点不匹配 | 改用新目录，比较两次 `split.json` 和 checkpoint 来源。恢复的是总轮次，不能与当前已完成轮次相同 |
| 作业成功但无模型 | 先检查 `status.json`、`run.log`、真实退出码和 `verify_run.py`，再看训练是否真的启动、是否有足够磁盘和正确挂载 |
| navhard 合成部分找不到 .pcd | 见 [官方说明](https://github.com/autonomousvision/navsim/issues/152)。重建 metric cache 无法补出传感器。v2 另训 LTF，参见[实验方案](experiment_plan.md) |
