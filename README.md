# AMP-mjlab-pt2

从 `AMP-mjlab-new` 提取的 PT2 独立训练包，只注册以下任务：

| 任务 ID | 配置目录 | 日志目录（`logs/rsl_rl/` 下） |
| --- | --- | --- |
| `PT2_gait` | `src/tasks/amp_loco/config/pt2_gait/` | `pt2_gait_amp_locomotion` |
| `PT2_gait_rough` | `src/tasks/amp_loco/config/pt2_gait_rough/` | `pt2_gait_rough_amp_locomotion` |
| `PT2_stair_v1` | `src/tasks/amp_loco/config/pt2_stair_v1/` | `pt2_stair_v1_amp_locomotion` |
| `PT2_up` | `src/tasks/amp_loco/config/pt2_up/` | `pt2_up_amp_locomotion` |
| `PT2_settle_teacher` | `src/tasks/settle/` | `pt2_settle/teacher` |
| `PT2_settle_adapt` | `src/tasks/settle/` | `pt2_settle/adapt` |
| `PT2_settle_finetune` | `src/tasks/settle/` | `pt2_settle/finetune` |

各任务共用 PT2 模型和镜像实现，模型与动作数据路径均相对于本包解析。`PT2_up` 从 `PT2_gait` 构建独立的环境与 PPO/AMP 配置。

## 安装与任务列表

在配有 NVIDIA GPU、驱动支持 CUDA 12.8 的 Linux 云服务器上，将整个项目目录复制到服务器，然后在项目目录运行：

```bash
bash install_cuda128.sh
conda activate pt2
```

脚本使用 Conda 创建 Python 3.11 环境，在其中安装 PyTorch `cu128`、`mjlab==1.2.0` 及训练依赖，检查 GPU 后列出已注册的 PT2 任务。如果服务器还没有 Conda，脚本会在当前用户目录安装 Miniforge。当前终端尚未初始化 Conda 时，先执行脚本末尾打印的 `source .../conda.sh` 命令。服务器需能访问 conda-forge、PyPI、PyTorch 下载站点，首次下载 Miniforge 时还需访问 GitHub。使用 `AMP_PT2_CONDA_ENV=自定义名称 bash install_cuda128.sh` 可指定其他环境名。

已有兼容的 `mjlab==1.2.0` 环境时，也可以直接安装项目：

```bash
conda activate mjlab
python -m pip install -e .
python scripts/list_envs.py
```

项目使用 `opencv-python-headless`。如果现有环境已经安装了 `opencv-python`，可使用上面的独立环境来避免两套 OpenCV 共用 `cv2`。

## 训练

```bash
python scripts/train.py PT2_gait --env.scene.num-envs=4096 --gpu-ids '[0]'
python scripts/train.py PT2_gait_rough --env.scene.num-envs=4096 --gpu-ids '[0]'
python scripts/train.py PT2_stair_v1 --env.scene.num-envs=4096 --gpu-ids '[0]'
python scripts/train.py PT2_up --env.scene.num-envs=4096 --gpu-ids '[0]'
```

可将 `--gpu-ids` 改成机器上可用的物理 GPU 编号。小规模启动时可将环境数设为 `16`，并传入 `--agent.max-iterations=2`。

## 配置与资产

各任务的配置工厂每次都创建独立对象。训练参数、数据路径和事件覆盖项可以在对应的配置目录中调整。

原有三个任务的基础参数位于各自的 `pt2_base/` 子目录。rough 的步态参数在其 `gait_base/` 中，stair 的视觉与楼梯配置在其 `pt2_watch/` 和 `pt2_stairs/` 中。机器人模型在 `src/assets/robots/pt2/`。两个 gait 任务默认使用 `src/assets/motions/pt2/pt2_umr/`，stair 使用 `src/assets/motions/pt2/pt2_stairs/`。

### PT2_up 倒地起身

`PT2_up` 使用 `src/assets/motions/pt2/pt2_stand_lying/`。启动时固定随机选择 `floor(环境数 × 0.40)` 个环境作为延迟复位子集。该子集从 `p1`（侧卧）、`p3`（仰卧）、`p6`（俯卧）的倒地帧初始化，连续倒地 400 个策略步（8 秒）后复位。起身脱离倒地判定后，当回合继续跟踪步态指令。其余环境从步态或站立示范初始化，倒地时立即复位。

AMP 从完整起身示范与步态示范中采样相邻帧。倒地恢复窗口内启用 `track_root_height`，目标为 PT2 默认基座高度 0.417 m，参数沿用 G1 的 `weight=1.0`、`std=0.3` 和 `delay_env_rew_ratio=3.5`。恢复期间保留 AMP 奖励和原有安全惩罚，暂停步态跟踪奖励。

默认训练和回放各使用 5 个环境，其中 2 个属于延迟复位子集。使用 4096 个环境训练时，子集包含 1638 个环境。

## 验证

```bash
python -m unittest discover -s tests -v
```

`EXTRACTION.json` 记录提取和同步时的源文件 SHA-256，便于追溯。
