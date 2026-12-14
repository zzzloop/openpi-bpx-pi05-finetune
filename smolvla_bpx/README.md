# 一代 BPX · SmolVLA 基线与 QDFM

独立于现有 π₀.₅ 四组。直接从官方 `lerobot/smolvla_base` 在现有第二阶段数据上微调，**不做额外的一阶段**。默认保持原版均匀打乱训练帧，不强制旧样本占 15%。新增的两种配对方法需使用各自的新实验名，不能从不同方法的断点续训。

| 训练方法 | 采样和可训练范围 | 对齐批次训练目标 |
| --- | --- | --- |
| 原版 `baseline` | 原始打乱，公开配置的训练范围 | 原生 CFM，无对齐批次 |
| 配对对照 `matched_cfm` | 3:1 与 15% 旧数据回放，额外训练最后两层文本注意力 Q/K | 原生 CFM，独立噪声、时间 |
| 新方法 `qdfm` | 与配对对照相同 | 组内共享噪声、时间；CFM + NC-DFM + 0.1 × (语义注意力 + 交换注意力) |

配对模式复用 π₀.₅ 已复核的 `reports/quadruples.json` 与同目录 `validation_split.json`，校验哈希、来源、留出组、角色、有效窗口和允许监督的边。训练步骤 4、8、12… 为对齐批，其余只算原生 CFM。每组按 Oa/L1、Oa/L2、Ob/L1、Ob/L2 排列。BS 必须为 4 的倍数；单卡 BS=144 时每个对齐批有 36 组，组间独立抽样，可能重复。NC-DFM 只比较同组归一化后的 18 个有效绝对动作维度，按流时间加权。注意力取最后两层指令到左眼图块的概率质量，排除特殊标记、状态、动作与补齐部分，仅在指定边上计算余弦相似度和对称 KL。训练时开放最后两层 Q/K 是为了让默认冻结的 VLM 收到注意力梯度，不是全量解冻；不改服务、工控机或权重形状。

配对方法在「核对数据与划分」后先点「GPU 预检 · 4 步」（BS=8，workers=0）。QDFM 特意覆盖两类已审核注意力边，分别检验 NC-DFM、语义和交换项梯度非零且有限。仅在预检使用这组指定样本，不从预检续训。正式训练记录每步 `loss.jsonl` 与最近的 `monitoring/last_quad.json`；验证和选模仍只用固定、未加辅助项的基础 loss。比较 QDFM 方法整体增益优先选配对对照，而不是直接把原版与 QDFM 之差归因于某一项。

命令行可给 `check` 或 `train` 加 `--method qdfm` 或 `--method matched_cfm`。例：`CUDA_VISIBLE_DEVICES=3 bash smolvla_bpx/run.sh train --method qdfm --name smol_qdfm_v001 --batch-size 72 --workers 16 --steps 8000 --save-every 2000 --eval-every 250`。与原版同样的 BS 不代表相同的显存占用。

- 数据默认读取 `/scratch/bpx_datasets/lerobot/replay15_v003/bpx/bpx_v1_counterfactual_v001`，划分读取同包的 `reports/validation_split.json`。LeRobot 0.3.3 直接读取 v2.1，不转换也不上传数据。
- 228 条训练轨迹参与更新和归一化；24 条验证轨迹只用于前向验证、选模和离线回放，10 条排除不参与。只向模型提供左眼、左腕、右腕；训练目标是数据中的 18 维绝对动作、30 Hz、30 步一段。
- 模型和日志写入 `/data/zk_ws/pi05_checkpoints/smolvla_bpx/<实验名>/<六位步数>/`。不同于 π₀.₅ 的 JAX 权重，使用本项目的 `serve` 启动，不用 OpenPI 工作台的 π₀.₅ 模型加载器。

## 独立控制台（推荐）

不改原 BPX 工作台，也不在原工作台添加菜单。首次在服务器联网安装公开权重，之后独立控制台和训练/推理均可离线启动：

```bash
cd ~/zzk_data/openpi-bpx-pi05-finetune
bash smolvla_bpx/setup_once.sh    # 只需执行一次；已装则跳过
bash smolvla_bpx/run.sh console   # http://127.0.0.1:8867/
```

控制台只监听服务器回环地址。远程使用 VS Code 转发端口 8867 或 SSH 本地转发，再在本机浏览器打开上面的地址。如果服务器仍需要 CPU1 亲和性限制，按已验证的服务器掩码启动，例如 `taskset -c 28-55,84-111 bash smolvla_bpx/run.sh console`，子进程继承该设置。

1. 选择训练方法，点击「核对数据与划分」，再选一张空闲 GPU 做预检。原版 2 步，配对模式 4 步。预检写出单独的 `smoke_` 实验。
2. 预检完成后，用新实验名点「开始微调」。在「训练与验证」看曲线、预览或载入续训配置。点击「选中验证最优权重」只修改下拉框，不启动推理。「回放验证集」另行计算动作误差并写出 JSON。
3. **工控机先停用原策略，原工作台停止 π₀.₅ 推理以释放 23789。** 在新控制台选 SmolVLA 权重并点「启动兼容推理」，等显示「已监听 23789」。工控机沿用原来的 IP、端口和代码，再由操作员确认是否启用策略。切回 π₀.₅ 同理：先停用工控机策略，再停止 SmolVLA 服务，最后启动 π₀.₅ 服务。控制台不会停止外部进程或启用机器人。

每个控制台同一时间只运行一个任务。关闭浏览器不影响已启动的任务；关闭控制台进程会停止它自己的任务，正式训练请在已有 tmux/常驻终端里启动。日志位于 `~/.local/state/bpx-smolvla/`（也支持 `--state-dir`），可直接从网页查看。换数据包时统一用 `console --release /path/to/release`；换模型盘用 `console --store-root /path/to/mount`。

## 验证、图表和续训

- **回放验证集**是用选定的 checkpoint 离线处理验证集；「每条轨迹样本数」是每条 episode 抽取的窗口起点数。JSON 保存动作误差（首帧 / 30 步动作块）及耗时，不包含逐帧预测。
- **绘制动作轨迹**是在「03 · 回放与推理」里选择同一个 checkpoint 和一条验证 episode。默认每 30 帧读取该帧的三路图像、任务指令和记录的本体状态，预测接下来 30 步并逐帧与数据集 `action` 对齐；可缩短重预测间隔，末尾填充不绘制。显示的是开环对照，不是实机反馈或任务成功率。结果目录为该实验下的 `trajectory_<step>_ep<episode>_<id>/`，含网页直接可看的 `trajectory.png`、逐帧 `trajectory.csv`、记下划分/种子/重预测间隔的 `report.json`。已生成的旧 JSON 不能反推出轨迹，需重新点绘制，不用重训。
- 轨迹图在同一批模型预测上并列对比示教、原始预测、旧 EMA、新曲率平滑。旧版最多混合 5 帧重叠再做单向 EMA（新值权重 0.5）；30 帧间隔没有重叠。新版在完整预测块内惩罚二阶差分，并把结果限制在邻近原预测的坐标范围内，不借用未来观测。曲率平滑曲线用与在线服务完全相同的块内处理；没有模拟工控机换块、网络延迟和反馈闭环，不能用这张图验证闭环成功率。CSV 保留四套逐帧数值；报告分别记录逐关节 MAE 与二阶差分 RMS，应一起看，不能只追求曲线更平。
- **可选在线平滑**：SmolVLA「03 · 回放与推理」和 π₀.₅「06 · 模型推理」都可勾选同一 `bpx_curvature_v1`；终端启动服务可传 `--bpx-smooth-actions`。默认关闭。处理发生在服务端输出 BPX 23 维绝对动作之后，只改双臂和头部；腰、夹爪、ROS1 桥接、控制周期和已有硬件限位逻辑不改。启动日志和握手元数据记录启用的版本；论文实验组保持设置一致。先用同一验证轨迹观察误差和去抖，再做工控机 dry-run。该算法不是 [Real-Time Chunking (NeurIPS 2025)](https://papers.nips.cc/paper_files/paper/2025/hash/300ccb2187dedd4edcc07f7e76d8e553-Abstract-Conference.html)，也不解决推理超时。
- 原始训练 Loss 逐步追加至 `loss.jsonl`，它来自随机训练批。选模则在固定的训练参考集和验证集上用相同的评估模式、固定随机种子、无梯度前向，对比同一种 SmolVLA loss。默认每 250 步和最后一步各评估两侧各 24 个完整 30 步窗口，尽量均衡覆盖各轨迹；可以调整间隔和每侧样本数。与 π₀.₅ 的不同模型损失不能直接横向比数值。
- `monitoring/protocol.json` 固化 episode、帧编号和评估种子；`validation.jsonl` 记录各次结果；`validation_summary.json` 指明最低验证 loss 的真实 checkpoint。连续两次验证损失上升、训练参考损失较两次前下降会提示过拟合风险，不自动停训。它是诊断信号，不代表已证实过拟合或真机最优。
- `monitoring/*_latest.png` 包括逐步训练 Loss、固定训练参考/验证曲线及差值、三路图像、18 维动作目标（非模型预测）。首步、验证步和常规保存步还会在 `monitoring/samples/<步数>/` 留下本批第一条样本的图片、指令、有效目标与帧号。每 10 步更新进度，训练曲线每 50 步及验证/保存时刷新。
- **常规保存与验证分开**：假设总步数 8000、保存间隔 2000、验证间隔 250，常规断点为 `002000/`、`004000/`、`006000/`、`008000/`。最后一步始终保存。若最低验证 loss 位于 3000 步，则额外保留 `validation_best/003000/`。刷新最低值时仍会写盘，成功发布新最优后才移除上一个由新版管理的额外最优；如果恰好与常规或最后一步重合则不重复存。不会自动清除旧版数字目录或常规断点。日志 `[save ...]` 标明原因，实验中断时可以从最新的完整常规或额外最优断点恢复。不要把个人文件放在自动管理的 `validation_best/` 内。
- 续训：在「训练与验证」选择原实验，点「载入续训设置」，确认 GPU 和**总步数**后继续。仅恢复最近完整断点；数据、划分、归一化、模型版本、BS、验证计划必须匹配。允许改 workers、保存间隔和总步数，沿用原学习率调度，不重启 warmup。按种子、轮次和已提交的步数恢复随机采样位置，不使用预取队列进度。旧版没有训练状态的权重仍能回放/推理，但不能断点续训或补造过去的验证曲线。
- 以 π₀.₅ 二阶段全局 BS=4、60000 步为例，按窗口起点数对照，SmolVLA 单卡 BS=144 可填 1667 步（240048 个样本，约 1.87 等效 epoch），验证间隔 100、每侧 24、保存间隔 500。此预算只匹配采样总量，不代表相同更新次数、数据分布或算力。

## 终端入口（可选）

从已有 OpenPI 仓库根目录运行。确认训练服务器为 x86-64 Linux（glibc ≥ 2.31，NVIDIA 驱动支持 PyTorch CUDA 12.4），模型盘已挂载且可写，指定 GPU 空闲。首次运行要联网安装 Python 3.11 独立环境并下载公开权重；之后训练、回放及启动服务不依赖联网。不改仓库根的 `.venv`。

```bash
bash smolvla_bpx/setup_once.sh
bash smolvla_bpx/run.sh check

# 先跑两步，验证真实数据、GPU 前后向及 checkpoint 写入。
CUDA_VISIBLE_DEVICES=2 bash smolvla_bpx/run.sh train \
  --name smoke_v001 --steps 2 --batch-size 2 --workers 0

# 正式训练，常规保存之外还会保存验证创新低和最终权重。
CUDA_VISIBLE_DEVICES=2 bash smolvla_bpx/run.sh train \
  --name replay15_v001 --steps 10000 --batch-size 4 --workers 4
```

新实验名必须唯一。可加 `--eval-every 100 --eval-samples 24` 自定义验证。恢复时对同一完整命令追加 `--resume`，调整 `--steps` 为目标总步数。`run.json` 记录划分、归一化、采样、验证与权重版本。数据放在别处时，给 `check/train/eval` 同样的 `--release`（或显式 `--dataset-root` 和 `--split`）。

## 离线验证，再启动真机服务

```bash
run=/data/zk_ws/pi05_checkpoints/smolvla_bpx/replay15_v001
CUDA_VISIBLE_DEVICES=2 bash smolvla_bpx/run.sh eval \
  --checkpoint "$run/010000" --samples-per-episode 8 \
  --output "$run/heldout_010000.json"

# 先停用真机策略，在旧 π₀.₅ 服务释放该端口后，才切到 SmolVLA。
# 只在机器人所在的受信任局域网内暴露这个服务。
CUDA_VISIBLE_DEVICES=2 bash smolvla_bpx/run.sh serve \
  --checkpoint "$run/010000" --host 0.0.0.0 --port 23789
```

回放不连接机器人。它通过与服务相同的推理适配器生成整段动作，记录第一步和整段在手臂/头部（弧度）、夹爪（BPX 原单位）上的平均绝对误差，以及耗时。可用 `--episodes` 指定验证集内的一部分用于快测。离线误差不是闭环成功率。

工控机仍使用原来的服务器 IP、`23789`、观测消息和控制桥。服务端接受原 BPX `qpos/images/prompt`，按现有映射输出 `actions`，形状为 **30×23**：绝对关节目标，固定腰部，双夹爪各还原成两个槽。这一层不发布电机指令、不关闭限位或急停。先看离线结果，再在可急停、有人监护、区域清空的条件下以原有保护配置试跑。
