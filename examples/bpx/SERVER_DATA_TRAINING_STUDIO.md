# OpenPI BPX 服务器数据与训练控制台

本控制台属于 **OpenPI 服务器仓库**，不是 ROS2 工控机采集仓库。它在训练服务器上编排 LeRobot v2.1 数据审计、毛刺扫描/清洗、HDF5 派生导出、归一化统计和 OpenPI 训练。

## 路径边界

- 代码、虚拟环境和小型归一化资产：`~/zzk_data/openpi-bpx-pi05-finetune`
- 数据、缓存和报告：`/scratch/bpx_datasets`
- 新训练的 checkpoint：`/data/zk_ws/pi05_checkpoints/<config>/<experiment>/<step>`；旧模型仍在 `/scratch/bpx_datasets/checkpoints`，不用迁移。
- 默认不会把数据集、checkpoint 或缓存写入 `/home`。

推荐目录：

```text
/scratch/bpx_datasets/
├── lerobot/             # LeRobot 权威数据集
├── cleaned/             # 独立清洗版本
├── exports/             # HDF5 等派生格式
├── checkpoints/         # 已有的旧 checkpoint（保留）
├── reports/             # 审计与毛刺报告
├── cache/
│   ├── huggingface/
│   └── uv/
├── tmp/
└── dashboard_state/     # 任务状态与日志
```

归一化统计仍由 OpenPI 按配置写入仓库的 `assets/<config>/.../norm_stats.json`。它很小，而且必须和训练 config 对应，不需要迁到 `/scratch`。

训练前确认 `/data/zk_ws` 所在数据盘已经挂载，并让训练账号拥有 `/data/zk_ws/pi05_checkpoints` 的写权限。启动工作台不要求新盘已就绪，仍能扫描旧模型；默认新目录不存在时不会开始正式训练。网页会把旧的默认训练目录切换到新盘，但保留续训表单的旧路径和手填的自定义目录。续训旧实验时使用原模型根目录（命令行显式传 `--checkpoint-base-dir=/scratch/bpx_datasets/checkpoints`）；Stage-2 的 `18000` 初始化权重也仍从旧路径读取。

## 首次启动

```bash
cd ~/zzk_data/openpi-bpx-pi05-finetune

mkdir -p \
  /scratch/bpx_datasets/lerobot \
  /scratch/bpx_datasets/cleaned \
  /scratch/bpx_datasets/exports \
  /scratch/bpx_datasets/reports \
  /scratch/bpx_datasets/cache/huggingface/datasets \
  /scratch/bpx_datasets/cache/uv \
  /scratch/bpx_datasets/tmp \
  /scratch/bpx_datasets/dashboard_state

# 确认新数据盘已挂载后再创建
mkdir -p /data/zk_ws/pi05_checkpoints

uv sync --frozen
```

上面的 `uv sync` 是完整 OpenPI 环境的首次部署步骤。对于已经能够训练和推理的服务器，更新仪表盘版本后不需要再次运行它。BPX Studio 的小型纯 Python Web 运行时已随 Git 仓库放在 `third_party/bpx_studio_wheels/` 中，不依赖 PyPI 或 `uv` 缓存。

## 日常离线启动

```bash
cd ~/zzk_data/openpi-bpx-pi05-finetune
bash scripts/start_bpx_studio.sh
```

启动脚本直接使用项目自己的 `.venv/bin/python`，并从仓库内的 wheel 文件导入 FastAPI/Uvicorn；不会调用 `uv`、不会安装或解析依赖、也不会访问 PyPI。仓库文件缺失时脚本会明确退出，不会在后台下载。需要修改监听地址或端口时再传参数：

```bash
bash scripts/start_bpx_studio.sh --host 127.0.0.1 --port 8866
```

`/scratch/bpx_datasets` 已经是程序内置默认值，因此日常启动不需要重复 `export BPX_DATA_ROOT`，也不需要传 `--data-root`；只有迁移数据盘时才使用这两个覆盖入口。

默认监听 `0.0.0.0:8866`，无需 token。在局域网浏览器打开 `http://服务器IP:8866/`。旧 `.server-token` 文件不再读取，无需删除。该入口允许访问者启动和停止服务器任务，按局域网共享控制台使用。

更新后重启原启动命令，浏览器强制刷新。运行只读检查：

```bash
python scripts/verify_bpx_studio.py
```

检查 API、默认数据链、磁盘和 GPU 状态，不会启动训练。GPU 查询超时、驱动缺失或异常行现在会显示具体诊断，并自动重试。

### 网页一键推理端口

“启动模型推理”显式传入 `--port=23789`，`scripts/serve_policy.py` 默认端口也为 `23789`，与现有工控机桥一致；不要与网页自身的 `8866` 端口混淆。更新后重启 Studio；在机器人策略已停用时，停止原推理服务，再从网页重新启动，日志应显示 `server listening on 0.0.0.0:23789`。已有运行进程不会因拉取代码自动切换端口，已有任务记录中的旧命令也不会改写。此修复不更改所选 checkpoint、Config、GPU、模型或训练行为。

「启动关节状态置零推理」用同一个 BPX π0.5 JAX checkpoint 和归一化文件，把模型输入的 18 维物理状态在归一化前置零，再照常生成提示词里的状态 token；不是把归一化后的数值置零，也不是删掉状态 token。三路实时图像和指令不变。解码关节增量仍以同一帧真实反馈为基准，工控机反馈检查和启停不变。先停用机器人策略，再停止当前服务并启动置零服务；两种模式使用同一端口，不能同时启动。日志 `BPX ZERO STATE` 标明选中了实验模式，建议先做 dry-run 对照。恢复原行为时，停止置零服务，点原「启动模型推理」。无需重训或重算归一化。

## 推荐操作顺序

### π₀.₅ 单条示教回放

在 `8866` 的「06 · 模型推理」中选择完整 checkpoint，在「单条示教离线回放」点「加载轨迹列表」，选择一条 episode，再点「绘制动作轨迹」。默认优先读该实验 `monitoring/validation_split.json` 指向的数据，只列出通过数据指纹与来源复核的验证 episode；没有匹配的训练划分时，只标为参考回放。可以填写另一个一代 BPX 30 Hz、标准 18 维 LeRobot 数据集的完整目录。片段至少要有一个完整动作块。

任务复用 π₀.₅ 推理的 Config、checkpoint 内的归一化资产和普通语言输入，固定噪声种子 42；按所选间隔从示教画面及状态重新预测，不读取真实机器人。图表和 CSV 保留示教、原始预测、同批预测的曲率平滑；另附三路相机预览和指标 JSON。原始训练评估和在线推理设置均不变，回放不模拟工控机换块或闭环。训练或在线服务占用同一工作台时，等待任务结束再开回放。需要该环境已有的本地 Pi05 tokenizer 缓存。结果保存在工作台状态目录的 `episode_replays/`，任务历史可以重新打开。

### Birch：三组核心消融

在「05 · 模型训练 → 训练流程 → Birch · 核心模块消融」选 `ccfa_no_cad`、`ccfa_no_qdfm` 或 `ccfa_ind_noise`。对应 Config 为 `pi05_bpx_cf_no_cad`、`pi05_bpx_cf_no_qdfm`、`pi05_bpx_cf_ind_noise`。均使用 Birch 原来的 `replay15_v003` 数据、四元组 Manifest、验证划分与训练部分归一化；分别新建实验，使用同一 Stage-1 优选 18000 权重、50000 更新、全局 BS=4、H=30。默认全参数微调，不使用 GradScale。不能拿旧的 Stage-1 优化器状态继续。

完整 QDFM 与三组消融都支持 `GPU 2,3 / FSDP=2` 或 `GPU 0,1,2,3 / FSDP=4`。双卡时页面仍填 `2,3`，工作台用 `nvidia-smi -L` 把它们解析为物理卡 UUID，再传给 CUDA；查询失败时不会用数字编号回退。双卡仍在一次更新内处理完整四元组，不把全局 BS 降为 2。先逐个执行「GPU 预检」，确认四次更新和 held-out CFM 均通过，再开正式训练。已有实验的断点续训仍须保持该实验原有的 FSDP 配置。

普通批次继续只算 FM。四元组批次：`ccfa_no_cad` 关闭所有注意力监督；`ccfa_no_qdfm` 只关闭差分流项；`ccfa_ind_noise` 独立采样四角色的噪声但仍共享时间与增强，保留注意力，且差分目标包含 `eps_i - eps_j`（即用 `v+A-eps` 计算残差）。不把独立噪声硬塞进原来的零噪声差目标。

保留各实验的 `monitoring/stage2_protocol.json`、`monitoring/validation.jsonl`、`monitoring/validation_split.json` 与实际使用的 checkpoint。三组与完整方法比较时，使用一条事先确定的 checkpoint 选择规则（例如都用最后一次更新的权重），同一组前提下再做 Task 3 真机试次。Fig. 4 的右侧模型下拉框可以选三个消融权重，复用同样的 Task 2/3 观测、指令、种子和图表设置。

### Fig. 4：Naive/QDFM 反事实注意力

在「06 · 模型推理」展开「Fig. 4 · 反事实注意力与动作分叉」。选择匹配的 `pi05_bpx_cf_naive_full` 和 `pi05_bpx_cf_ours` 权重，填两条英文指令。请从 Oa、Ob 各选一条轨迹的同一阶段（建议开始伸手前，默认第 0 帧；若全片开头是长等待，先按视频确定目标可见的帧）。每个布局实际只读取一帧，固定三路图像和状态，程序替换语言；两组共享噪声和归一化。禁止用八次执行各自的画面拼成同观测反事实。

- LeRobot 输入：填写直接包含 `meta/info.json` 的数据集目录（例如 `/scratch/bpx_datasets/lerobot/replay15_v003/bpx/bpx_v1_counterfactual_v001`），再填 Oa 和 Ob 的 episode、帧号。不预先筛选成功片段；论文可用保留数据或独立录制，并记录取样规则。
- NPZ 输入：两份服务器上的无 pickle 数值观察，包含 `left_eye`、`left_wrist`、`right_wrist`（各 HWC、360×640×3、uint8 RGB）、同一时刻 `qpos`（18/23 维 BPX 模型坐标，不是电机原始值）。仅有 MP4、试次评分 H5 或动作数组不够；不要拿未同步状态或全零替代。
- 完成后提供统一色标叠图、换指令后的左右臂关节距离与夹爪差、原始头部 RGB、`fig4_arrays.npz`（动作 `[2,2,2,H,18]`＋热图 `[2,2,2,16,16]`，顺序模型/布局/指令）及 `fig4.json`。权重顺序加载，不启动服务器或机器人。它是单对布局的描述性可视化；热区和动作分叉不等于抓对，应结合目标位置与多次真机成功率。

### 归一化进度与启动诊断

`Downloading data: 80/80`、`Generating train split: ... examples` 是 LeRobot/Hugging Face 初始化数据/缓存的日志，**不是归一化完成**，也不是本项目的训练/验证留出划分。Studio 只把 `Computing stats: ...` 计入归一化进度；保存文件并成功退出前最多显示99.9%，最终以任务`succeeded`和对应`norm_stats.json`为准。

归一化任务会打印`[BPX NORM]`阶段：依赖导入 → Config/训练划分 → LeRobot加载和时间戳校验 → 数据加载器/设备 → 首批数据 → 统计汇总 → 保存。依赖/启动阶段超过60秒会自动输出执行堆栈；它是诊断提示，不会因为该提示终止任务。

Studio为**归一化子进程**设置`JAX_PLATFORMS=cpu`与空的`CUDA_VISIBLE_DEVICES`，不再为了输入加载器的JAX设备/分片初始化访问GPU。RunningStats算法、动作变换、批量、worker数和训练/验证清单不变；训练任务仍使用用户选择的CUDA编号，不继承该子进程的CPU后端设置。未修改系统环境或依赖。命令行单独运行时可同样只对该命令设置`JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= ...`。

旧任务在更新代码后不会改变已启动的Python/设备初始化；仍挂起时先从页面终止该归一化任务，关闭/重启Studio并强制刷新页面，再创建新任务。运行中旧归一化任务的错误缓存进度会在Studio重启时从原日志重新解析；不会伪造其成功或删除任务记录。

服务器回归：`.venv/bin/python -m pytest src/openpi/bpx_studio/normalize_progress_test.py -q`。本机仅做静态检查，真实卡顿是否由GPU初始化造成仍需新阶段日志/堆栈核实，不能把CPU后端规避等同于已诊断硬件故障。

### W&B 记录与云端 403

仪表盘训练默认设置**子进程** `WANDB_MODE=offline`，不让可选的云端日志连接阻塞训练。模型训练页可选“离线记录 / 在线同步 / 关闭 W&B 记录”；在线模式需要用户明确选择，并自行具备服务权限和可用网络。API 未传该字段的旧页面/客户端同样默认离线；不改系统、父进程或其他项目的 W&B 设置，不修改已有 API key。

`WANDB_DIR` 指向当前实验的 checkpoint 根目录（Orbax 在 W&B 初始化前创建），新实验默认日志位于 `/data/zk_ws/pi05_checkpoints/<config>/<experiment>/wandb/`，不继续往代码目录或 `/home` 累积 W&B run 图像/日志。工作台原有 `monitoring/` 下的训练/验证 Loss、JSONL、CSV、图表和选模依据独立保留。切换 W&B 模式不更改训练损失、数据、统计、GPU、batch/FSDP、保存频率或优化器。

2026-10-31 的日志已在启动约8秒后越过 GPU 初始化、创建 Orbax 管理器，随后在 `init_wandb → wandb.init` 得到 `failed to upsert bucket: 403 Forbidden`。这是云端请求拒绝，不是数据损坏或显存不足；403 的具体网络/账号/权限原因仅凭该日志不能区分。离线模式是解除云端依赖，不声称修好了云端授权。

锁定 SDK 0.19.11 的依据：[离线初始化跳过登录](https://github.com/wandb/wandb/blob/v0.19.11/wandb/sdk/wandb_init.py)、[环境变量及 run 目录实现](https://github.com/wandb/wandb/blob/v0.19.11/wandb/sdk/wandb_settings.py)。离线 run 不自动上传，后续手动同步需单独授权；离线续训可能产生独立 W&B 日志分段，不应将云端 run 的 resume 等同于训练优化器恢复。训练 resume 仍以完整 Orbax checkpoint 和原 Config/划分/选模协议为准。若 Config 已设置 `wandb_enabled=False`，原训练入口仍优先关闭 W&B。

此处403发生在数据加载和首步优化前，日志显示0个 checkpoint；重试应使用“生成未使用的实验名”并选择新实验，不要为复用空目录删除文件或误选 resume。拉取更新后重启 CPU1 仪表盘、强刷页面，W&B选“离线记录”；无需重算归一化或重建 Suite。新任务日志应显示 `WANDB_MODE=offline` 及当前实验下的 `WANDB_DIR`。命令行直接运行 `train.py` 的原默认行为没有改动，若要同样离线需自行为该次命令设置 `WANDB_MODE=offline`，CPU1服务器仍应使用原CPU绑定包装器。

### 只有物理 CPU1 可用的服务器

用户报告双路服务器 CPU0 疑似故障时，先限制**新进程**只在 CPU1 上运行，而不是重装 PyTorch：

```bash
cd ~/zzk_data/openpi-bpx-pi05-finetune

# 先单独验证导入；不读数据、不加载模型，最长等待约50秒。
timeout -k 5s 45s .venv/bin/python -u -m openpi.bpx_studio.cpu_affinity \
  --socket 1 -- .venv/bin/python -u -c 'import torch; print("TORCH IMPORT PASS", torch.__version__)'

# 验证通过后，关闭旧仪表盘，再用这个入口启动。
bash scripts/start_bpx_studio_cpu1.sh
```

此入口读取 Linux `physical_package_id`，选取当前进程被允许使用的 CPU1 在线逻辑核心；不猜核心编号的前后半段，不混淆 CPU 插槽、逻辑 CPU 和 NUMA 节点。
找不到 CPU1 或绑定失败就明确退出，不主动退回 CPU0。启动日志打印实际核心列表；仪表盘之后新建的归一化、训练及其 workers 继承此绑定，任务日志也记录实际 affinity。注意：普通 affinity 不是 cgroup 硬隔离，底层库仍可能主动改绑；下述补丁针对本次已确认的 hwloc x86 探测越界。
任意插槽可用 `BPX_CPU_SOCKET=<插槽ID> bash scripts/start_bpx_studio.sh`；未指定时原启动方式不变。
手动执行其他程序也可以使用上面的 `cpu_affinity --socket 1 -- <命令>` 包装器。

先在旧页面终止挂起的归一化任务，再关闭旧页面服务、重启并新建归一化任务；**已有独立任务不会被自动迁移、停止或改变 CPU 绑定**。
此功能只限制运行 CPU，不修改 GPU 编号、batch、workers、数据划分、归一化算法、训练损失、依赖或系统配置；不设置 NUMA 内存策略。
CPU0 故障目前为用户提供的信息，尚无硬件诊断。必须以 CPU1 单独导入和实际归一化结果验收；如果仍超时，再取原生调用栈，不能声称硬件问题已修好。

#### GPU 初始化仍卡住：hwloc 主动改绑（2026-10-31）

现场证据：训练主线程在 XLA `PlatformUtil::GetStreamExecutors` 等待 LWP 3800132；该线程的 `Cpus_allowed_list: 0`，原生栈为 `CudaExecutor::Init → ReadNumaNode → NUMANumNodes → hwloc_topology_load → hwloc_x86_discover → hwloc_look_x86 → hwloc_linux_set_tid_cpubind → sched_setaffinity`。虽然父进程绑定 CPU1（28–55、84–111），hwloc 的 x86/CPUID 探测会临时自行改绑，因此仅依靠继承 affinity 不足。已确认阻塞路径，不据此认定 CPU0 具体硬件故障。

修复：显式 `cpu_affinity --socket ...` 包装器在启动新程序前，将 `HWLOC_COMPONENTS` 加入 `-x86`，保留其他原有组件设置。只跳过会主动绑核的 x86 探测，Linux/sysfs 拓扑后端仍可用；不切换 CPU 训练，不关闭 CUDA，不改 batch、FSDP、显存比例、损失函数或数据。普通未使用绑定包装器的启动不设置该变量。不写 `.bashrc`、系统配置或虚拟环境，不重装 hwloc/JAX。

依据：[hwloc 2.x 组件选择文档](https://github.com/open-mpi/hwloc/blob/hwloc-2.10.0/doc/hwloc.doxy)及[x86 后端实现](https://github.com/open-mpi/hwloc/blob/hwloc-2.10.0/hwloc/topology-x86.c)。`-x86` 是禁用拓扑发现组件，不是禁用 x86 指令集。

旧进程已初始化中的 hwloc 不会因更新文件或另开终端 export 而改变。先从仪表盘终止旧的挂起训练，确认目标进程退出，再拉取代码；不用重算统计或重建 Suite。不要重置共享服务器 GPU，不要停止别人的进程。

单独验证 GPU2/3 初始化（在服务器执行，不加载模型、不读数据、不预分配大块显存；超时只结束这个测试进程）：

```bash
cd /home/kemove/zzk_data/openpi-bpx-pi05-finetune
timeout -k 5s 90s .venv/bin/python -u -m openpi.bpx_studio.cpu_affinity \
  --socket 1 -- env CUDA_VISIBLE_DEVICES=2,3 JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u -c \
  'import faulthandler; faulthandler.dump_traceback_later(30,repeat=True); import jax; d=jax.devices(); assert len(d)==2 and all(x.platform=="gpu" for x in d),d; print("TWO-GPU INIT PASS",d,flush=True); faulthandler.cancel_dump_traceback_later()'
```

通过后，关闭旧仪表盘服务，再执行 `bash scripts/start_bpx_studio_cpu1.sh`，强刷页面并启动新训练任务。新启动日志与任务日志应有 `HWLOC_COMPONENTS=-x86`。GPU 2、3 和训练参数保持原选择；用新实验名避免覆盖已有输出。补丁在本机只做静态检查，是否完全解除本机房阻塞须以上述服务器验证和实际训练 step 推进为准。

服务器回归（本机只做静态语法检查，不运行训练/依赖测试）：

```bash
.venv/bin/python -m pytest src/openpi/bpx_studio/cpu_affinity_test.py -q
```

### 毛刺算法与复核

`isolated-excursion-v2` 使用逐维、原始单位的相邻帧跳变量，不按所有关节共用一个阈值。
自动修复要求：中心帧相对前后帧都超过 `jump_thresholds`，前后帧差不超过
`neighbor_thresholds`，并且中心值是局部峰或谷。修复值取两侧均值。
相邻候选相互依赖时不修改，避免把交替振荡翻转成新的异常。

持续阶跃、多个连续异常点、首尾跳变不会直接平滑。报告记录修复后仍超过阈值的
相邻帧跳变数量与位置；页面显示前 100 个位置，JSON 每文件每特征最多保留 200 个示例。
这些跳变可能是真实快速动作，也可能是异常，需人工查看原轨迹。
结构审计 PASS 只表示结构和数值有效，不代表轨迹已没有异常。
旧报告不含剩余跳变统计，更新算法后请重新扫描。

单帧真实快速往返动作也可能满足孤立峰值条件，算法无法只靠三个采样点判断动作意图。
因此关节弧度、夹爪开合量和其他维度必须分别设置阈值；不要直接照抄示例阈值。
工具拒绝跨 episode、缺帧或乱序帧插值，保留未修改数据的原列精度，且不改写源数据。

本地回归包含小型真实 MP4/Parquet 的审计 → 清洗 → 复审 → HDF5 导出，
以及归一化/训练/推理的命令与路径绑定。它不替代服务器真实数据训练和模型效果验证。

### 工作流程

约定的数据流如下；仪表盘会自动填入这些路径：

```text
采集仓库 recordings/lerobot/bpx_v2_humanoid_raw
  → /scratch/bpx_datasets/lerobot/bpx/bpx_v2_humanoid_raw
  → 数据审计与毛刺扫描
  → /scratch/bpx_datasets/lerobot/bpx/bpx_blocks_multitask_v2
  → 归一化
  → OpenPI 训练
  → /data/zk_ws/pi05_checkpoints/<config>/<experiment>/<step>
  → checkpoint 推理服务
```

1. 将工控机采集仓库 `recordings/lerobot/bpx_v2_humanoid_raw` 中冻结的数据集同步到服务器对应的 `_raw` 目录。
2. `headers` 审计会逐个核对 MP4 容器、尺寸和 FPS；正式冻结数据集前再执行一次 `full` 全帧解码。
3. 先执行“扫描毛刺”。扫描报告与清洗报告分别保存，不会相互覆盖；逐维阈值必须与当前机器人的 state/action 维度和单位匹配。
4. 点击“查看扫描报告”，在浏览器内按 feature/维度筛选命中点。每个命中点都能查看 episode、帧号、关节名、前后值、修复候选值、可调半径的前后帧曲线，以及命中帧全部数值维度。
5. 确认候选合理后再“生成清洗版本”。工具用硬链接快速复制，只有发生修复的 Parquet 会被原子替换；源数据集保持不变，并对输出重新审计。
6. 点击“查看清洗报告”复核清洗前后曲线。只有报告标记为已实际修复、清洗后数据审计通过，且操作者点击“确认清洗结果”后，页面才允许对该清洗数据集计算归一化；报告文件发生变化会自动要求重新确认。
7. 需要兼容其他工具时再从清洗后的 LeRobot 导出 HDF5。导出目录不可已存在，结果附带 SHA-256 manifest。
8. 归一化和训练始终共用同一个 Config。页面会读取该 Config 的 `repo_id`，明确展示实际 LeRobot 数据目录、归一化写入路径和训练加载路径，并检查它们是否与毛刺清洗输出贯通。
9. 默认使用 32 workers 计算全部归一化统计。检查 `norm_stats.json` 后启动训练。两张 48 GiB GPU 的已验证基线为 CUDA `2,3`、显存比例 `0.96`、global batch `2`、FSDP `2`。
10. Experiment name 会检查当前 config 的已有目录并从 `bpx_v2_humanoid_bs2_v001` 开始递增，防止覆盖已有实验；仍允许人工改名。
11. “模型推理”同时扫描 `/data/zk_ws/pi05_checkpoints`、`/scratch/bpx_datasets/checkpoints` 与手动填写的训练根目录，列出同时具有 `params/` 和 `assets/` 的完整 checkpoint（包括有 `selection.json` 的优选归档），忽略 `.orbax-checkpoint-tmp-*`。列表标出来源和 `Config / Experiment / Step`，选择后自动匹配推理 Config，使用该模型的绝对路径启动 `serve_policy.py`。停止按钮会终止该推理任务。

## Config 与数据源的严格关系

`scripts/compute_norm_stats.py` 不接受任意数据集目录。它只接受 `--config-name`，再从该 OpenPI Config 的 `data.repo_id` 解析数据源：

```text
HF_LEROBOT_HOME/<repo_id>
```

训练也通过同一个 Config 读取同一 `repo_id`，并加载该配置指定的 `norm_stats.json`。因此“清洗输出目录”和“Config 实际数据集”相同，才表示数据链真正贯通。控制台会显示绿色、黄色或红色状态，并在不一致时要求二次确认；归一化统计写入路径与训练加载路径不一致时则直接阻止操作。

当前默认 `pi05_bpx_full_low_mem_multitask_v2` 是**第一代机器人已有模型的兼容入口**，实际读取 `bpx/bpx_blocks_multitask_v2`，并不等于尚未定型的二代清洗目录 `bpx/bpx_v2_humanoid`。在二代机器人的关节顺序、动作维度、相机键和末端执行器契约确定前，不能安全地伪造一个二代 Config。契约完成后必须新增二代专用 Config，使其 `repo_id` 指向 `bpx/bpx_v2_humanoid`，届时页面会自动显示全链路贯通。

视频检查下拉框只改变 MP4 检查强度；无论选择哪一项，Parquet 中的 state/action 有限值与维度、episode/frame/task 索引以及时间戳都会完整检查：`none` 只核对 MP4 路径集合，`headers` 还逐个打开容器检查视频流、尺寸和 FPS，`full` 再逐帧解码并核对精确帧数。

毛刺修复只处理按阈值识别出的 `observation.state` 与 `action` 孤立单帧异常，以前后帧均值替换。它不会对整段轨迹做低通平滑，也不会修改连续异常、首尾帧、正常快速动作或视频。清洗输出使用硬链接节省空间：在同一文件系统上删除原始目录后，清洗目录中的链接及已重写 Parquet 仍然有效；但会失去重新调整阈值并复现清洗的原始基线，因此正式论文数据建议冷备原始集、毛刺报告和阈值文件。

`norm_stats.json` 仅保存各数值维度的均值、标准差和分位数等统计量，不复制视频或 episode，通常只有数 KB。放在仓库 `assets/<config>/<repo_id>/` 下是 OpenPI 的既定绑定方式；控制台会同时显示实际大小，并验证计算写入位置与训练加载位置完全相同。

## 毛刺阈值文件

一代 BPX 30 FPS、18 维有效顺序数据可先使用 `examples/bpx/bpx_18d_spike_thresholds_scan.json` **仅扫描**。这份文件是未经当前数据集标定的初筛起点，不是可以无条件自动清洗的标准。适用范围、单位与限制见同目录 `BPX_18D_SPIKE_SCAN_CN.md`。数据维度/顺序/单位、采样率或机器人改变时必须重新评估；换任务但数值契约不变时可复用为初筛起点。

阈值文件必须为每个 state/action 维度分别提供跳变阈值和邻点一致阈值：

```json
{
  "observation.state": {
    "jump_thresholds": [0.25, 0.25],
    "neighbor_thresholds": [0.25, 0.25]
  },
  "action": {
    "jump_thresholds": [0.25, 0.25],
    "neighbor_thresholds": [0.25, 0.25]
  }
}
```

上例只有两维，只说明格式，不能直接用于真实机器人。实际数组长度必须严格等于对应特征维度。算法仅在中心点同时远离前后两点、且前后两点彼此接近时，用前后均值替换中心点；不会平滑整段轨迹。

## HDF5 导出：image 和 video 均支持

旧版导出器只接受 `dtype=video`；新版直接解码 Parquet 中 `dtype=image` 的图片字节或源数据集内图片路径，也支持 MP4 与 image 混合的相机特征。不需要先转 MP4。导出保持源帧序，检查 frame_index、时间戳、episode 长度、图像形状及视频帧数，图像统一写为 RGB uint8，不缩放、不裁剪、不做图像增强。

建议在“指定 episode”先填 `0`，输出目录填一个尚不存在的新目录，例如 `/scratch/bpx_datasets/exports/combined_check_ep0`。留空才导出全部；可填 `0,2,5` 选择几条，编号不重排。HDF5 是解码后像素数组，gzip/lzf 为无损压缩；整体体积可能大于 MP4 数据，先用单条结果估算磁盘，不要直接全量导出。

离线启动脚本已经安装好依赖时，也可直接使用项目 Python：

```bash
.venv/bin/python -m openpi.bpx_studio.hdf5_exporter \
  /scratch/bpx_datasets/lerobot/bpx/bpx_blocks_combined \
  /scratch/bpx_datasets/exports/combined_check_ep0 \
  --episodes 0 --workers 1 --compression gzip --compression-level 4
```

每条输出如下：

```text
episode_000000.hdf5
├── action                         # 原数值、原维度（本例 T×18）
├── frame_index                    # 源帧号
├── task_index                     # 逐帧任务索引
└── observations
    ├── qpos                       # 原 state（本例 T×18）
    ├── timestamp                  # 源时间戳
    └── images/<camera>             # T×H×W×3 RGB uint8
```

文件属性保留 FPS、相机颜色约定、源 features、源 episode 元数据与任务语言映射；目录附 SHA-256 manifest。state/action 的浮点精度不改变，不归一化、不转 delta，也不把 18 维重新扩展为一代 raw-23。它用于通用 HDF5 检视和派生处理，不能直接假定与旧版要求 raw-23 的 HDF5 训练/评估工具兼容。LeRobot 源、原模型、归一化均不改动。

## 训练与续训约束

控制台最终调用仓库原生 `scripts/train.py`，不会另写训练实现。新实验使用 `overwrite`；中断续训使用 `resume`。续训时 config、实验名、checkpoint 根目录、batch、FSDP 设备数、保存间隔和长期保留间隔必须与原实验一致，训练总 steps 可以增加。

### Checkpoint 总保留上限

新实验填写「启用的划分清单」，将「启用的选模 Suite」留空，并设置总保留上限 `N ≥ 3`。在固定的验证样本和噪声下，每次取该次评估的各批次 Loss 均值。取所有已评估步骤中原始验证 Loss 最低的一步（并列保留较早者），与图中 `best evaluated step` 算法一致。不平滑、不计算验证/训练比值；固定训练参考 Loss 仅用于对照和预警。推理页标为「最佳验证 Loss」。验证最低代表离线 Loss 最小，不代表真机最优。

同一常规保存周期内只在主机内存缓存一份当前最优的实际评估权重，不复制优化器；刷新纪录会替换内存副本，普通保存边界或正常结束时才写盘。例如 13,000 步最低、15,000 步到保存点，归档的是 13,000 步的权重。内存余量不足或无法可靠判断时回退到当步直接保存。强制终止或训练异常可能丢失当前周期尚未落盘的候选；已经写完的最佳和续训检查点不受影响。训练日志中的 `Buffered` 表示尚未写盘，`Saved` 表示归档完成。

具体保留三类：一份验证最优权重、一份固定编号 `15000` 的完整检查点，以及最近 `N−2` 个完整续训点。到 `15000` 会额外触发保存，即使普通保存间隔没有命中这一步；它不随后续保存轮转。若它暂时就是最近点，则两个角色使用同一个完整检查点；还没到 `15000` 时也不会有这个点。其他普通续训点仍按原间隔和最终步保存。

固定和最近点都在实验目录的数字子目录中，含完整优化器状态。验证最优路径记录在 `validation_checkpoints/index.json`，可推理或初始化新的微调，但不可断点续训。若续训时已超过 `15000` 且该检查点不在盘上，日志会提示无法补回。旧版比值策略实验不追加固定点，以免占用旧预算或动到旧归档。

未启用固定验证时，继续保留最近 `N` 个；明确填写选模 Suite 时，沿用独立的原多指标候选策略。已启动的任务不热更新；没有验证归档索引的更早实验仍按原策略续训。不能从历史 Loss 曲线找回没有留存的权重。

任务在独立进程中运行，关闭网页不会停止任务；任务命令、环境变量、日志和训练指标保存在 `/scratch/bpx_datasets/dashboard_state/server_jobs`。同一时间只允许一个重任务，避免两次训练或数据写入互相争抢资源。
