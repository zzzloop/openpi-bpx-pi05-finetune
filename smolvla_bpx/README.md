# 一代 BPX · SmolVLA 基线

独立于现有 π₀.₅ 四组。直接从官方 `lerobot/smolvla_base` 在现有第二阶段数据上微调，**不做额外的一阶段**。采用原版 SmolVLA 行为克隆，不使用 QDFM 损失和四元组采样。默认均匀打乱训练帧（不强制旧样本占 15%），原有划分不变。它是外部基线，不是控制同起点和采样的消融。

- 数据默认读取 `/scratch/bpx_datasets/lerobot/replay15_v003/bpx/bpx_v1_counterfactual_v001`，划分读取同包的 `reports/validation_split.json`。LeRobot 0.3.3 直接读取 v2.1，不转换也不上传数据。
- 训练只读 228 条训练轨迹及其统计；24 条验证轨迹只用于回放，10 条排除不参与。只向模型提供左眼、左腕、右腕；训练目标是数据中的 18 维绝对动作、30 Hz、30 步一段。
- 模型和日志写入 `/data/zk_ws/pi05_checkpoints/smolvla_bpx/<实验名>/<六位步数>/`。不同于 π₀.₅ 的 JAX 权重，使用本项目的 `serve` 启动，不用 OpenPI 工作台的 π₀.₅ 模型加载器。

## 在服务器运行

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
