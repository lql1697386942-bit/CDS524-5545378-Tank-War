# CDS524 强化学习课程作业 - 基于 DQN 的坦克大战

基于深度 Q-Learning (DQN) 的坦克大战游戏，完全贴合 CDS524 课程作业要求。

## 技术栈

- **语言**: Python 3.8+
- **游戏/UI**: Pygame
- **强化学习**: PyTorch (DQN)
- **辅助**: numpy, pickle, matplotlib

## 项目结构（GitHub 仓库建议）

```
tank-game/
├── game_classes.py      # 游戏基础类：Tank, Player, Enemy, Bullet, Game
├── dqn_model.py         # DQN 网络、经验回放、Agent
├── trainer.py           # 训练逻辑、模型保存、训练曲线
├── main.py              # 主入口，模式切换
├── colab_tank_dqn.py    # Colab 单文件版（可直接复制运行）
├── requirements.txt
├── README.md
├── dqn_tank_model.pth   # 训练后生成的模型（需先训练）
├── replay_buffer.pkl    # 经验池（可选）
└── training_curve.png   # 训练曲线图（训练后生成）
```

## 环境配置

### 本地运行

```bash
pip install -r requirements.txt
# 或
pip install pygame torch numpy matplotlib
```

### Google Colab

1. 新建 Notebook，第一个单元格执行：
```python
!pip install pygame torch numpy matplotlib pyvirtualdisplay -q
```

2. 复制 `colab_tank_dqn.py` 全部内容到新单元格运行。

3. 若 Colab 无显示设备，在代码中设置 `USE_HEADLESS = True`，将仅输出训练日志，无 UI。

## 运行说明

### 模式切换

在 `main.py` 或 `colab_tank_dqn.py` 中修改：

```python
MODE = "train"   # 训练模式：300 轮 DQN 训练
MODE = "play"    # 对战模式：加载模型，玩家 vs AI
```

### 训练模式

```bash
python main.py
# 或单文件版
python colab_tank_dqn.py
```

- 自动执行 300 轮训练
- 实时显示：训练轮数、epsilon、累计奖励
- 训练完成后保存：
  - `dqn_tank_model.pth` - 模型参数
  - `replay_buffer.pkl` - 经验池
  - `training_curve.png` - 训练曲线

### 对战模式

1. 确保已运行过训练模式，存在 `dqn_tank_model.pth`
2. 将 `MODE` 改为 `"play"`
3. 运行程序

**按键说明**：
- `Y` - 开始游戏
- `W A S D` - 移动
- `SPACE` - 射击
- `R` - 重启
- `ESC` - 退出

## 核心设计

### 状态空间（42 维）

- 敌方坦克坐标 (2 维，归一化)
- 10 个威胁子弹的坐标 + 方向 (40 维)

### 动作空间（5 个离散动作）

- 0: 上, 1: 下, 2: 左, 3: 右, 4: 停止

### 奖励函数

- **正奖励**：生存 +1、与子弹保持安全距离 +0.5
- **负奖励**：靠近边缘 -2、被击中 -2、处于子弹路径且过近 -2

### DQN 参数

| 参数 | 默认值 |
|------|--------|
| 学习率 | 0.001 |
| 折扣因子 γ | 0.95 |
| 批次大小 | 32 |
| epsilon 初始 | 1.0 |
| epsilon 最小 | 0.01 |
| epsilon 衰减 | 0.995 |

## 性能评估

训练完成后，`training_curve.png` 包含：

1. **累计奖励曲线** - 评估策略优化效果
2. **AI 生存步数** - 每轮存活时间
3. **Epsilon 变化** - 探索率衰减过程

## 常见问题

- **Colab 无法显示窗口**：设置 `USE_HEADLESS = True`，使用 headless 训练
- **对战模式提示未找到模型**：先运行训练模式生成 `dqn_tank_model.pth`
- **Pygame 初始化失败**：确保已安装 `pygame`，本地需有图形环境

## 许可证

课程作业用途。
