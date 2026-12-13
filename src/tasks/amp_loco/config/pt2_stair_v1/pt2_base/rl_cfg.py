"""PT2 自有 PPO／AMP 配置：网络、优化、左右镜像与判别器。

本地类型仅继承 mjlab 基础配置，不再继承 PT1 或 MOBO 的任务类型。
"""

from dataclasses import dataclass, field
from typing import Any

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from src.assets.robots.pt2 import PT2_JOINT_NAMES

from .constants import MOTION_DATASET_DIR, PT2_AMP_BODY_NAMES, PT2_ANCHOR_NAME


@dataclass
class RslRlAmpSymmetryAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """为基础 PPO 配置补充本地 AMPPPO 支持的镜像选项。"""

  # 显式声明字典类型，确保训练命令行也能解析并显示这组参数。
  symmetry_cfg: dict[str, Any] | None = None


@dataclass
class RslRlAmpRunnerCfg(RslRlOnPolicyRunnerCfg):
  """在通用 runner 上补充 AMP 字段，供共享 AMPOnPolicyRunner 消费。"""

  # 风格奖励系数、专家轨迹来源及预加载转移数量。
  amp_reward_coef: float = 0.3
  amp_motion_files: str = ""
  amp_num_preload_transitions: int = 200000
  amp_task_reward_lerp: float = 0.75  # 混合奖励中任务奖励的比例。
  amp_discr_hidden_dims: list[int] = field(default_factory=lambda: [1024, 512, 256])
  # 21 个受控关节的最小探索标准差；刚体顺序和参考坐标用于构造 AMP 输入。
  min_normalized_std: list[float] = field(
    default_factory=lambda: [0.05] * len(PT2_JOINT_NAMES)
  )
  amp_body_names: tuple[str, ...] = ()
  amp_anchor_name: str = ""


def pt2_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  """完整列出 PT2 的有效参数，调参可直接在本文件定位。"""
  return RslRlAmpRunnerCfg(
    # 一、策略／价值网络：独立 MLP，均采用 512→256→128 和 ELU。
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={  # 高斯策略；scalar 表示直接学习标准差参数。
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    # 二、PPO 更新：每批 rollout 做 5 轮、每轮拆成 4 个 minibatch。
    algorithm=RslRlAmpSymmetryAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",  # 根据 KL 与 desired_kl 的差异自适应调整学习率。
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      class_name="AMPPPO",
      # 数据增强与镜像损失同时启用；回调必须使用 PT2 自己的关节轴符号约定。
      symmetry_cfg={
        "use_data_augmentation": True,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.1,
        "data_augmentation_func": "src.tasks.amp_loco.config.pt2.symmetry:compute_symmetric_states",
      },
    ),
    # 三、采样与日志：每个环境采集 24 步后更新，按 100 次迭代保存模型。
    experiment_name="pt2_turn_amp_locomotion",
    logger="tensorboard",
    save_interval=500,
    num_steps_per_env=24,
    clip_actions=100.0,
    max_iterations=100001,
    # 四、AMP：本地专家数据、判别器结构和任务／风格奖励混合参数。
    amp_reward_coef=0.3,
    amp_motion_files=MOTION_DATASET_DIR,
    amp_num_preload_transitions=200000,
    amp_task_reward_lerp=0.75,
    amp_discr_hidden_dims=[1024, 512, 256],
    min_normalized_std=[0.05] * len(PT2_JOINT_NAMES),
    amp_body_names=PT2_AMP_BODY_NAMES,
    amp_anchor_name=PT2_ANCHOR_NAME,
  )
