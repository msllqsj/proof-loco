# 仓库贡献指南

## 架构与修改位置

先从任务 ID 找到环境类和 Runner，再沿继承关系确定改动范围。优先复用 Isaac Lab、LocoLab 和 Z_RL 的实现。单个任务的差异放在子类或配置覆盖中，修改共享基类时检查所有受影响的任务。

`source/proof_parkour/proof_parkour/` 包含 Go2 环境。LocoLab 通过插件入口加载 `proof_parkour.tasks`，请勿在 `tasks/__init__.py` 中反向导入 `locolab.tasks`。下表路径相对于包内的 `tasks/locomotion/parkour/`。

| 修改内容 | 代码位置 |
| --- | --- |
| 任务 ID、别名、环境与 Runner 入口 | `config/go2_parkour/__init__.py` |
| 场景、传感器、观测组和回放设置 | `config/*_env_cfg.py` |
| 自定义奖励、观测、事件的实现 | `mdp/` |
| 绑定 MDP 函数，设置权重、参数、动作与终止条件 | `config/go2_parkour/mdp_cfg/` |
| PPO、蒸馏、观测分组和模型选择 | `config/go2_parkour/agents/` |

`VanillaHeightmapParkourGo2EnvCfg` 是公共基类。PROOF Heightmap 和 Vanilla Vision 直接继承它，PROOF Vision 继承 Vanilla Vision。Vision 环境在 `__post_init__` 中仅保留两项速度跟踪奖励用于记录。

- 包内 `assets/` 存放机器人配置、URDF、网格和传感器代码。根目录 `assets/` 存放演示素材。
- `source/z_rl_proof/proof_rl/` 中，`rl_cfg.py` 通过 `class_name` 关联 `models/` 和 `algorithms/`，共享网络组件放在 `modules/`。改类名或模块路径时核对 Runner 和配置中的字符串引用。
- `scripts/z_rl/` 调用 LocoLab 的训练与回放入口。项目专用参数和导出逻辑放在 `project_args.py`。

## 保持仓库简洁

- 优先扩展现有模块和配置，只改与任务相关的代码。避免重复实现、未使用的抽象和注释掉的旧代码。
- `scripts/` 只放可复用的操作入口。回归测试放在 `tests/test_*.py`，测试函数以 `test_` 开头。训练和回放不得依赖测试代码。
- 一次性排查用临时目录。日志、检查点和导出文件放在 `logs/` 下。交付前用 `git status --short` 核对改动，清理本次产生的临时文件和调试输出。

## 代码风格与兼容性

- Python 使用 4 个空格缩进。函数和模块用 `snake_case`，常量用全大写，普通类用 `PascalCase`。作为 MDP 函数调用的 `ManagerTermBase` 子类沿用 `snake_case`。
- Isaac Lab 配置使用 `@configclass` 和 `*_cfg.py`。训练环境类以 `EnvCfg` 结尾，保留配套的 `EnvCfg_PLAY`，供 LocoLab 自动注册 `-Play` 任务。模型内部的 `LatentSpec` 沿用 `@dataclass`。
- 仓库未统一配置格式化或静态检查工具。保持邻近代码风格，避免无关重构和整文件重排。

### 地形与关节

- `utils/terrains/terrains_cfg.py` 中的 `ROUGH_TERRAINS_CFG` 用于预训练，`PARKOUR_TERRAINS_CFG` 用于跑酷。增删地形时核对 20 列的分配、重置、指令、奖励、遮蔽和虚拟障碍物名单。
- `utils/terrains/stepping_stones.py` 中的 `NARROW_TERRAINS` 控制窄路重置、指令和奖励。`PIT_TERMINATION_TERRAINS` 只含 `hf_steppingstones` 和三种梅花桩。修改坑深或足端碰撞球时核对 `mdp/terminations.py` 中同一只脚的高度、受力和实际所在地图块。
- 以 `mdp_cfg/__init__.py` 的 `JOINT_NAMES` 为准，核对 `prop`、`priv` 的关节观测、`actions.joint_pos.action.joint_names`、`preserve_order` 和 `assets/unitree.py` 的对称映射。

### 教师与学生

| 输入端 | Vanilla 观测组 | PROOF 观测组 |
| --- | --- | --- |
| PPO 教师 Actor | `prop`, `heightmap` | `prop`, `heightmap`, `exterio_mask` |
| PPO 教师 Critic | `priv`, `heightmap` | `priv`, `heightmap` |
| 蒸馏教师 | `prop`, `heightmap` | `prop`, `heightmap`, `depth_corrupt` |
| GRU / RSSM 学生 | `prop`, `depth_image` | `prop`, `depth_image` |

PROOF 先计算延迟深度图，再取同一帧的 `depth_corrupt`，值为 0 表示深度失效。更改观测时同步检查环境、Runner 的 `obs_groups`、模型输入和门控监督。

新建蒸馏任务时，学生从教师检查点加载本体感知编码器、归一化器和策略头。保持特征顺序与教师一致。Vanilla 学生使用 `[prop_latent, mu, last_prop]`，PROOF 学生使用 `[prop_latent, last_prop, gate * mu]`。调整维度或排列时核对 `group_latent_slices`、旧检查点加载和 ONNX 导出。

## 开发与验证

按 [README.md](README.md) 安装依赖并激活 Python 3.12 环境。在仓库根目录按需运行以下命令，替换示例检查点路径。

```bash
# 可编辑安装并列出任务
uv pip install -e source/proof_parkour -e source/z_rl_proof
python scripts/list_envs.py

# 在 CPU 上检查地形几何、课程比例和触底终止
python tests/test_stake_terrains.py

# 检查环境重置和步进，按 Ctrl+C 停止
task=Proof-Heightmap-Parkour-PPO-Go2
python scripts/random_agent.py --task "$task" --physics ovphysx --num_envs 1

# 教师预训练冒烟测试
python scripts/z_rl/train.py --task "$task" --physics ovphysx \
    --num_envs 64 --max_iterations 1 --pretrain_terrain

# 临时缩短 PROOF 学生预热，覆盖预热和行为学习
python scripts/z_rl/train.py --task Proof-Vision-Parkour-Distill-Go2 --physics ovphysx \
    --num_envs 64 --max_iterations 2 --teacher_checkpoint /absolute/path/to/teacher.pt \
    agent.algorithm.latent_warmup_iterations=1

# 回放与任务匹配的检查点
python scripts/z_rl/play.py --task "$task" --physics ovphysx \
    --num_envs 4 --viser --checkpoint /absolute/path/to/model.pt
```

仓库没有统一的覆盖率门槛。默认运行相关回归测试和小规模验证。

- **任务与地形** 核对任务 ID、配置入口和 `-Play` 变体。随机动作和回放会均分地形比例，训练比例以配置为准。回放时加 `--select_terrain stakes3` 或 `--pretrain_terrain --select_terrain hf_steppingstones`。继续训练用 `--resume`。
- **蒸馏** PROOF 和 Vanilla 默认均预热 500 次。测试 Vanilla 时切换到对应任务和教师检查点，用 `agent.algorithm.warmup_iters=1` 替换示例中的预热参数。确认损失有限，预热结束后出现 `behavior` 损失且策略头恢复更新。
- **学生推理** 同步检查 `models/export/student_export.py`。回放命令选用学生任务和检查点，将 `--viser` 换成 `--export_onnx`。用相同输入和初始状态，对比 PyTorch 与 `depth_encoder.onnx`、`actor.onnx` 串联后的多步动作和循环状态。PROOF 还需对比门控结果。

## 提交与交付

提交标题用简短的小写英文，以动词开头，如 `move z_rl_proof into source folder`。交付时说明改动、验证命令、结果和未验证项。PR 中注明相关任务 ID、物理后端和关联议题，地形或运动表现有可见变化时附演示片段。
