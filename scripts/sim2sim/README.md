# PROOF Go2 · MuJoCo Sim2Sim

在项目根目录运行。脚本直接加载 Z-RL 训练检查点，在 CPU 上执行 PROOF 高度图教师或视觉学生策略，无需启动 Isaac Lab 或导出 ONNX。

## 快速开始

按[仓库安装说明](../../README.md)激活 Python 3.12 环境，使用与本仓库配套的 Z-RL。脚本优先读取当前仓库的 `source/z_rl_proof/proof_rl`。已用 MuJoCo 4.2.0 验证。除 PyTorch、TensorDict、NumPy 和 PyYAML 外，窗口模式需要 GLFW，显示 URDF 网格还需要 trimesh、pycollada 和 fast-simplification。

```bash
# 如训练环境中缺少仿真或显示依赖
uv pip install mujoco==4.2.0 glfw trimesh pycollada fast-simplification

# 使用仓库自带的训练 URDF 检查场景，无需权重或图形桌面
python scripts/sim2sim/sim2sim.py --urdf --list-spawns

# 高度图教师，从上楼梯入口出发
python scripts/sim2sim/sim2sim.py --urdf --policy teacher --spawn stairs_up

# 视觉学生，指定蒸馏检查点
python scripts/sim2sim/sim2sim.py --urdf --checkpoint /path/to/run/model_9999.pt
```

## 检查点

| 策略 | 任务 | 默认检查点目录 |
| --- | --- | --- |
| `--policy student`（默认） | `Proof-Vision-Parkour-Distill-Go2` | `logs/z_rl/parkour_proof_vision_distill` |
| `--policy teacher` | `Proof-Heightmap-Parkour-PPO-Go2` | `logs/z_rl/parkour_proof_heightmap` |

未指定 `--checkpoint` 时，脚本在对应目录下选择时间戳最新且包含检查点的训练目录，再按数字选择最大的 `model_N.pt`。启动时会打印完整路径。

请保留该次训练的 `run/params/agent.yaml`，并只加载可信的训练目录。教师可使用 PPO 的 actor 或蒸馏检查点内的 teacher。学生支持当前和旧版 GRU 检查点。使用 `Proof-Vision-Parkour-RSSM-Distill-Go2` 或其他目录中的权重时，通过 `--checkpoint` 指定文件，脚本根据配置识别模型。

## 使用 Unitree 的 Go2 XML

不加 `--urdf` 时，脚本优先使用 `UNITREE_GO2_XML`。未设置时，从仓库的父目录开始逐级向上查找 `unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml`。需保留 XML 同目录下的 `assets/`，无需安装 MJLab。启动日志的 `[robot]` 行显示实际路径。

```bash
# 仅当仓库放在其他位置时设置
export UNITREE_GO2_XML=/path/to/unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml
python scripts/sim2sim/sim2sim.py

# 只加载沟槽地形
python scripts/sim2sim/sim2sim.py --terrain gap --difficulty 0.2
```

请选择单独的机器人文件 `go2.xml`。`scene_go2.xml` 自带平地和电机，会与跑酷地形及 PROOF 执行器冲突。脚本保留 MJCF 的质量、惯量、关节和碰撞形状，沿用 PROOF 的初始姿态、PD 参数、力矩上限和虚拟深度相机。两种模型的动力学有差异，切换后步态和轨迹可能变化。

## 键盘和视角

点击仿真窗口后按住按键，可同时移动和转向。松开对应按键会清零该轴的速度指令，机身需要短暂时间减速。窗口失焦、复位和暂停都会清除按键状态。

| 操作 | 功能 |
| --- | --- |
| ↑ / ↓ | 前进 / 后退 |
| ← / → | 左右横移 |
| W / A / S / D | 沿机身朝向向前、向左、向后、向右推一次 |
| F | 循环切换移动速度，正常 → 快速 → 慢速 → 正常 |
| Q / E | 左右转向 1.0 rad/s |
| 空格 | 清零所有速度指令 |
| R | 回到当前出生点，清空历史观测、上一动作和网络记忆 |
| `[` / `]` | 循环切换上一个或下一个出生点并复位 |
| `-` / `+` | 降低 / 提高地形难度，每次 0.1。也可直接按 `=` 或使用小键盘加减键 |
| P | 暂停或继续 |
| V | 切换感知预览，默认显示 |
| 鼠标左键拖动 / 滚轮 | 围绕机身旋转视角 / 缩放 |
| 鼠标右键拖动机器人 | 在鼠标落点持续施力，松开撤力 |
| 左键双击 | 选中机身或腿部的一个点，双击地面取消选中 |
| Ctrl + 右键 / 左键拖动 | 拉动 / 扭转已选部位 |
| 拖动时按住 Shift | 切换拖动平面或旋转轴 |
| Esc | 退出 |

按住方向键时按 F 立即切换速度，每次按下只切换一档。窗口左上角显示当前档位，复位和切换出生点时保留档位。转向角速度和仿真时间倍率不变。

| 档位 | 前进速度 | 后退和横移速度 |
| --- | --- | --- |
| Normal（默认） | 0.9 m/s | 0.4 m/s |
| Fast | 1.1 m/s | 0.5 m/s |
| Slow | 0.5 m/s | 0.25 m/s |

左上方的 Command 和 Actual 依次显示机身坐标系的前向速度、横向速度和转向角速度。学生右上方从左到右显示策略实际收到的两帧深度图，较亮表示较远。Gate 为原始门控值，OPEN / CLOSED 为滞回处理后是否使用视觉估计。教师的黄色点为高度扫描命中位置。

## 机身扰动

### 鼠标拖拽

运行窗口模式，直接在机身或腿上按住右键拖动。默认在竖直平面内拉动，向上拖可以提起机器人。按住 Shift 再拖动可在水平面内推拉。松开鼠标立即撤力，机器人会保留已经获得的速度。

也可以像 MuJoCo Viewer 一样，先用左键双击选中一个点，再从窗口内任意位置按住 Ctrl 拖动。右键施加拉力，左键施加旋转力矩。未选中时，Ctrl 拖动会尝试选中光标下的部位。双击地面取消选择。

黄色标记表示选中的点，拖拽时可看到红色目标和连线。左上角显示部位名称，以及外力（N）和力矩（N·m）的大小。拖拽使用 MuJoCo 原生弹簧阻尼模型，每个物理步更新一次，不受 `--push-speed` 影响。暂停、窗口失焦、复位或切换出生点时会自动撤力。暂停时不能拖动物体。

### 键盘和定时扰动

按一次 W/A/S/D，给机身叠加一次水平速度增量，默认 0.5 m/s。按住不会连发，也不会改变方向键的行走指令。机器人转向后，手动扰动方向跟随机身航向。橙色箭头指向推动方向，左上角显示世界坐标系下的速度增量，持续 0.6 秒。终端的 `[push]` 行记录仿真时间和实际增量。

默认关闭自动扰动。下面的定时和随机扰动都可用于窗口模式和无窗口模式。

```bash
# 站立时，在第 2 秒向世界 +Y 推，第 4 秒向世界 -X 推
python scripts/sim2sim/sim2sim.py --urdf --policy teacher --terrain flat --headless \
    --duration 6 --push-at 2 0 0.5 --push-at 4 -0.5 0

# 每 3 秒随机推一次，固定随机序列，键盘推力和随机扰动每轴上限为 0.7 m/s
python scripts/sim2sim/sim2sim.py --urdf --policy teacher --spawn stakes3 \
    --push-interval 3 --push-speed 0.7 --push-seed 42
```

- `--push-at SEC DVX DVY` 直接指定世界坐标系 X、Y 速度增量（m/s），可重复传入。同一控制步的扰动会相加。
- `--push-interval` 单独使用时沿用训练配置，每 10 秒触发一次。指定秒数可调整间隔。两轴分别在 `[-push_speed, +push_speed]` 内均匀采样，默认随机种子为 42。`--push-speed` 不影响 `--push-at` 的显式增量。
- 时间和间隔取最近的 20 ms 控制步，在该步开始时触发。无窗口运行时需让 `--duration` 大于最后一次扰动时间。暂停时不计时，按 R 或切换出生点会重新开始计时，并从相同种子重放随机序列。

## 场景和出生点

`--terrain parkour` 沿世界 +X 串联下表各段。用 `--spawn` 指定组合地图中的出生点，或用 `--terrain` 单独加载该段。单独加载后出生点位于世界原点。场景使用 MuJoCo 碰撞几何体，障碍尺寸参考训练范围。同一难度下布局固定。

`--difficulty` 设置初始难度，默认 0.2。运行或暂停时按 `-` 和 `+` 可在 0 到 1 之间调节，左上角显示当前难度。调级会重建整张地图，机器人回到当前出生点，观测、策略记忆和扰动计时一同复位。窗口、视角、速度档位和暂停状态保留。到达上下限后继续同向调节不会复位，单独加载 `flat` 时调级无效。

如果新地形无法安全支撑 `--spawn-pose`，脚本会暂时移除这个自定义点。正在使用该点时会改用最近的地形入口。调回可用难度后，可用 `[` 或 `]` 再次选中自定义点。

| 名称 | 地形 | 难度 0 至 1 |
| --- | --- | --- |
| `flat` | 平地 | 单独加载时为 100 × 100 m |
| `stairs_up` / `stairs_down` | 10 级直楼梯 | 每级高 8–20 cm，宽 30 cm |
| `slope` | 上坡、平台、下坡 | 坡度 0–0.45 |
| `discrete` | 错落方块 | 高 5–20 cm |
| `hurdle` | 两道窄障碍 | 高 20–45 cm |
| `gap` | 两条沟槽 | 宽 15–80 cm，深 40–80 cm |
| `climb` | 两个宽平台 | 高 30–70 cm |
| `drop` | 三级高落差下台阶 | 每级高 25–55 cm |
| `stakes1` | 双列梅花桩 | 桩宽 30→15 cm，纵向间隙 10→30 cm，两列内侧相距约 30 cm |
| `stakes2` | 连续窄道 | 宽 40→20 cm |
| `stakes3` | 左右交错梅花桩 | 桩宽 30→15 cm，纵向间隙 0→10 cm，左右中心相距约 40 cm |
| `stonebridge` | 间隔石板桥 | 石板沿前进方向长 35→25 cm，横向宽 100→60 cm，间隙 30→50 cm |
| `rails` | 内外两圈方形围栏 | 高 5→35 cm，内外圈厚度分别为 8 和 15 cm |
| `hf_steppingstones` | 预训练用错排踏石 | 石宽 40→20 cm，间隙 5→15 cm |

新增六段各占 8 × 8 m，出生点在中心，朝向 +X。三种梅花桩和石板桥沿 X、Y 两轴交叉铺设。中心平台边长 2 m，踏石区域的平台边长 1 m。石板桥下方坑深 30 cm，梅花桩和踏石下方坑深 20 cm。自定义出生点不能设在坑底。仿真中踩到坑底不会自动重置，按 R 可重试。

窄路训练的前进指令为 0.3–0.8 m/s。建议按 F 切到 Slow（0.5 m/s），站稳后直行。用 `[` 和 `]` 可以在组合路线中依次切换地形。

```bash
# 查看当前难度下各入口的坐标、地表高度和朝向，无需加载模型
python scripts/sim2sim/sim2sim.py --difficulty 0.5 --list-spawns

# 组合路线从双列桩开始，按 ] 依次切换到窄道、交错桩和石板桥
python scripts/sim2sim/sim2sim.py --urdf --policy teacher --spawn stakes1 --difficulty 0.2

# 仅加载交错梅花桩，使用 0.5 m/s 的前进指令
python scripts/sim2sim/sim2sim.py --urdf --policy teacher --terrain stakes3 --headless --duration 6 --command 0.5 0 0

# 保留完整路线，从指定入口开始
python scripts/sim2sim/sim2sim.py --terrain parkour --spawn climb --difficulty 0.3

# 自定义世界坐标 X、Y（米）和偏航角（度），0° 朝 +X，90° 朝 +Y
python scripts/sim2sim/sim2sim.py --spawn-pose 0 0.5 90
```

`--spawn` 与 `--spawn-pose` 互斥。自定义位置会检查中心和支撑区域的地面，自动设置机身高度，拒绝越界、沟槽、过大高差或初始穿模。自定义点会加入本次运行的循环列表。遇到跌倒、卡住或走出有限赛道时按 R 重试。高难度地形的通过率取决于模型和控制指令。

**建议先让 Go2 站稳约 1 秒，再按 ↑。**

## 无窗口验证

```bash
# 全速运行 12 秒仿真，给定前进指令
python scripts/sim2sim/sim2sim.py --headless --duration 12 --command 0.9 0 0

# 检查教师在平地向左转向
python scripts/sim2sim/sim2sim.py --headless --policy teacher --terrain flat --duration 3 --command 0 0 1

# 自动化测试，缺少本地权重时跳过对应模型的闭环测试
python tests/test_sim2sim.py -v
```

`--command VX VY WZ` 仅用于无窗口模式，范围依次为 [-0.5, 1.1]、[-0.5, 0.5] m/s 和 [-1.5, 1.5] rad/s。默认零指令。无窗口默认运行 10 秒，窗口默认持续运行。`--duration` 按实际执行的仿真步累计，暂停期间不计时。结束时输出机身位置和机身向上轴在世界 Z 轴上的投影，接近 1 表示直立。

## 对齐和运行环境

- 物理步长 5 ms，策略周期 20 ms。关节按 FR、FL、RR、RL 排列，每腿依次为 hip、thigh、calf。位置目标采用训练默认角加缩放动作，位置执行器增益为 25 和 0.5，力矩限制 ±30 Nm。
- `--urdf` 使用本仓库训练用的 `go2_description_with_camera_30_bottom_collision_iit_inertia.urdf`，并按 `assets/unitree.py` 的设置补充关节转子惯量、摩擦和黏性阻尼。默认 XML 保留自身的关节动力学参数。
- 两套策略使用相同的 450 维本体观测，每项各自按从旧到新的顺序保留 10 帧。教师读取航向对齐的 18 × 9 高度图，感知掩码为 1。
- 学生以 20 Hz 采集地形光轴深度，48 × 27 图像四边各裁去 2 像素，经过高斯模糊和 0.1–2.0 m 归一化后选取间隔 100 ms 的两帧。仿真关闭训练时的随机延迟、噪声与图像破坏，保留模型自身的 GRU 或 RSSM 记忆和视觉门控。
- 在 WSLg 中脚本默认仅为本进程启用 Mesa 软件渲染，以减少传统 OpenGL 绘制调用的开销。可用 `LIBGL_ALWAYS_SOFTWARE=0 python scripts/sim2sim/sim2sim.py` 对比本机默认渲染器。没有图形桌面时使用 `--headless`。
