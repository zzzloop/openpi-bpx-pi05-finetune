# 一代 BPX · SmolVLA 基线

独立于现有 π₀.₅ 四组。直接从官方 `lerobot/smolvla_base` 在现有第二阶段数据上微调，**不做额外的一阶段**。采用原版 SmolVLA 行为克隆，不使用 QDFM 损失和四元组采样。默认均匀打乱训练帧（不强制旧样本占 15%），原有划分不变。它是外部基线，不是控制同起点和采样的消融。

- 数据默认读取 `/scratch/bpx_datasets/lerobot/replay15_v003/bpx/bpx_v1_counterfactual_v001`，划分读取同包的 `reports/validation_split.json`。LeRobot 0.3.3 直接读取 v2.1，不转换也不上传数据。
- 训练只读 228 条训练轨迹及其统计；24 条验证轨迹只用于回放，10 条排除不参与。只向模型提供左眼、左腕、右腕；训练目标是数据中的 18 维绝对动作、30 Hz、30 步一段。
- 模型和日志写入 `/data/zk_ws/pi05_checkpoints/smolvla_bpx/<实验名>/<六位步数>/`。不同于 π₀.₅ 的 JAX 权重，使用本项目的 `serve` 启动，不用 OpenPI 工作台的 π₀.₅ 模型加载器。

## 独立控制台（推荐）

不改原 BPX 工作台，也不在原工作台添加菜单。首次在服务器联网安装公开权重，之后独立控制台和训练/推理均可离线启动：

```bash
cd ~/zzk_data/openpi-bpx-pi05-finetune
bash smolvla_bpx/setup_once.sh    # 只需执行一次；已装则跳过
bash smolvla_bpx/run.sh console   # http://127.0.0.1:8867/
```

控制台只监听服务器回环地址。远程使用 VS Code 转发端口 8867 或 SSH 本地转发，再在本机浏览器打开上面的地址。如果服务器仍需要 CPU1 亲和性限制，按已验证的服务器掩码启动，例如 `taskset -c 28-55,84-111 bash smolvla_bpx/run.sh console`，子进程继承该设置。

1. 点击「核对数据与划分」，再选一张空闲 GPU「GPU 预检 · 2 步」。预检会使用真实训练数据写出一个带 `smoke_` 前缀的权重，以验证保存和后续加载。
2. 预检完成后，用新实验名点「开始微调」。训练时可看本地日志和 loss；完成后从下拉框选择权重，「回放验证集」产生 JSON。
3. **工控机先停用原策略，原工作台停止 π₀.₅ 推理以释放 23789。** 在新控制台选 SmolVLA 权重并点「启动兼容推理」，等显示「已监听 23789」。工控机沿用原来的 IP、端口和代码，再由操作员确认是否启用策略。切回 π₀.₅ 同理：先停用工控机策略，再停止 SmolVLA 服务，最后启动 π₀.₅ 服务。控制台不会停止外部进程或启用机器人。

每个控制台同一时间只运行一个任务。关闭浏览器不影响已启动的任务；关闭控制台进程会停止它自己的任务，正式训练请在已有 tmux/常驻终端里启动。日志位于 `~/.local/state/bpx-smolvla/`（也支持 `--state-dir`），可直接从网页查看。换数据包时统一用 `console --release /path/to/release`；换模型盘用 `console --store-root /path/to/mount`。

## 终端入口（可选）

从已有 OpenPI 仓库根目录运行。确认训练服务器为 x86-64 Linux（glibc ≥ 2.31，NVIDIA 驱动支持 PyTorch CUDA 12.4），模型盘已挂载且可写，指定 GPU 空闲。首次运行要联网安装 Python 3.11 独立环境并下载公开权重；之后训练、回放及启动服务不依赖联网。不改仓库根的 `.venv`。

```bash
bash smolvla_bpx/setup_once.sh
bash smolvla_bpx/run.sh check

# 先跑两步，验证真实数据、GPU 前后向及 checkpoint 写入。
CUDA_VISIBLE_DEVICES=2 bash smolvla_bpx/run.sh train \
  --name smoke_v001 --steps 2 --batch-size 2 --workers 0

# 正式训练，默认保留每 2000 步和最终权重。
CUDA_VISIBLE_DEVICES=2 bash smolvla_bpx/run.sh train \
  --name replay15_v001 --steps 10000 --batch-size 4 --workers 4
```

实验名要唯一，不覆盖旧实验。日志写入 `loss.jsonl`，`run.json` 记录数据划分、规范化和公开权重版本。Checkpoint 保存为可推理权重，不含优化器；本入口不做断点续训。显存不够先降低 `--batch-size`。数据放在别处时，给 `check/train/eval` 同样的 `--release`（或显式 `--dataset-root` 和 `--split`）。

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
