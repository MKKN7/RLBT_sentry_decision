# RoboMaster 2027 哨兵 RL／BT 决策原型

面向 RoboMaster 哨兵（RMUL／RMUC）的任务级强化学习与行为树决策研究代码。策略只负责在合法任务候选中做选择，瞄准、开火、热控和底盘执行不属于本仓库范围。

本仓库只保留 **RL／BT 决策部分**：候选任务建模、策略网络、奖励、规则与经济计算、UC 回城／确认价值估计、影子评分，以及对应的配置和测试。**不包含导航仿真**（CAD 网页工作台、Point-LIO／Nav2／MPPI、MuJoCo 场景、体素地形与支撑地图）、巡检／比赛／补给仿真工作流、AI 生成的实验报告、`runs/` 训练产物和本地代理工作区。

> 当前所有实验都基于公开 alphaRM-JAX 的简化 3v3 场景，不是正式 UL／UC 比赛环境，也不接入真实导航、裁判系统或实车。代码和测试结果不代表比赛胜率。

## 快速开始

要求 Python 3.11 及以上。主要依赖：`numpy`、`scipy`、`torch`、`onnx`、`onnxruntime`。

```bash
python -m pip install -e ".[dev]"

# 运行全部测试（当前 275 项）
pytest -q
```

训练和实验会把结果写到 `runs/`，该目录已被 `.gitignore` 排除。

## 目录结构

```text
.
├── configs/                 # 场景、实验注册和回血语义配置
├── data/
│   ├── rule_facts.json      # UC 规则事实
│   ├── rmul_rule_facts.json # UL（RMUL）规则事实
│   └── references/          # alphaRM-JAX 上游快照与哈希清单
├── rl_bt/                   # 决策、策略、规则、经济与价值估计模块
├── scripts/                 # 训练、评估、报告入口
├── tests/                   # 决策层单元测试
├── pyproject.toml
└── THIRD_PARTY.md
```

## 主要模块

### 任务与策略

| 模块 | 作用 |
| --- | --- |
| `rl_bt/alpharm_task_env.py` | 单学习器任务级封装，复用已发布的 alphaRM ONNX 演示环境 |
| `rl_bt/strategy_scenarios.py` | 角色平衡的隔离场景适配器（`anchors`／`balanced`／`base_guards`） |
| `rl_bt/policy.py` | 候选评分的小型 MLP；critic 仅训练时使用 |
| `rl_bt/temporal_policy.py` | 仅使用可观测输入的 MLP／GRU 任务策略 |
| `rl_bt/temporal_baselines.py` | 有状态的行为树参考策略 |
| `rl_bt/rewards.py`、`reward_components.py` | 奖励配置与分项诊断，不改变仿真动力学 |
| `rl_bt/contracts.py` | BT 侧执行器共享的版本化意图校验 |
| `rl_bt/geometry.py` | 简化地图上的平面几何代理 |

### 规则、经济与裁判协议

| 模块 | 作用 |
| --- | --- |
| `rl_bt/uc_rules.py`、`ul_rules.py` | UC／UL 可单独测试的计时与胜负计算，不是完整裁判模拟器 |
| `rl_bt/healing.py` | UC 回血计算，不推断位置或钱包 |
| `rl_bt/economy.py` | UC 购买记账的保守参考实现 |
| `rl_bt/resource_executor.py` | 离线远程回血事务与效果适配器，无实时裁判 I/O |
| `rl_bt/referee_protocol.py` | RMU 2027 V1.0.0 选定的载荷解析（上游已完成帧与 CRC 校验） |
| `rl_bt/ul_observation.py` | 严格带时间戳的 UL 公开裁判观测投影 |

### 影子评分与价值估计

| 模块 | 作用 |
| --- | --- |
| `rl_bt/team_rendezvous_shadow.py` | 非接触式队友会合的只读影子评分 |
| `rl_bt/uc_checkpoint_ppo.py` | 有限停止回放上的同策略 PPO（动作集由 BT 过滤） |
| `rl_bt/uc_confirmation_availability.py` | 用检查点已有观测预测新的确认是否会出现 |
| `rl_bt/uc_confirmation_budget.py` | 用公开时间与路线几何约束影子等待 |
| `rl_bt/uc_return_value.py` | 等待第二次回城提示的公开状态成本估计 |
| `rl_bt/uc_report_value.py` | 对一次新报告的有限观察价值 |
| `rl_bt/uc_utility_shadow.py` | 离线 UC 继续／回城选择的评分，不拥有派发权或安全门 |

## 训练与评估入口

以下命令都在仓库根目录执行，输出默认写入 `runs/`。

```bash
# 简化任务选择 PPO（alphaRM 3v3）
python scripts/train_phase1.py --steps 4096 --num-envs 2

# 角色平衡策略 v2：MLP 或 GRU
python scripts/train_strategy_v2.py \
  --run runs/strategy_v2_demo --memory mlp --seed 271 --decisions 4096

# 使用注册配置跑完整策略实验
python scripts/run_strategy_v2_experiment.py \
  --registration configs/strategy_v2_experiment_20261118.json

# 时序／全局策略 pilot（MLP／GRU 双 seed，固定预算）
python scripts/run_temporal_experiment.py \
  --registration configs/temporal_strategy_experiment_20261117.json

# 场景对照探针与冻结评估
python scripts/probe_strategy_scenarios.py --out runs/scene_probe
python scripts/evaluate_strategy_v2.py \
  --checkpoint runs/strategy_v2_demo/final.pt \
  --support-mode anchors --split validation --out runs/eval_demo

# 由已记录的产物生成报告，不重新 rollout
python scripts/report_strategy_v2.py \
  --registration configs/strategy_v2_experiment_20261118.json \
  --runs runs/strategy_v2_demo --evaluation runs/eval_demo --out runs/report_demo
```

`scripts/probe_uc_healing.py`、`scripts/evaluate_phase1.py`、`scripts/report_training_progress.py` 分别是 UC 回血探针、phase1 配对评估和训练曲线导出入口。

## 第三方来源

`data/references/alpharm_jax_review/` 保留 CaptainKAZ/alphaRM-JAX 提交 `9f2489ce78e46f0e37a21e90d4b11a0a1a94c4d2` 的未修改选取文件及原 Apache-2.0 许可证。文件哈希和选取范围见 `data/references/alpharm_jax_review_manifest.json`。本仓库新增的任务封装、奖励、规则与策略代码均在上游快照之外，未修改上游文件。详见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 边界说明

- 简化 alphaRM 3v3 仅用于任务级决策研究，规则、经济与裁判计算是部分实现，不能当作正式比赛裁判系统。
- 仓库不包含导航、定位、感知与实车执行代码，也不包含任何真实比赛遥测。
- 训练预算、随机种子和评估切分写在 `configs/` 的注册文件里；测试集不参与模型选择。
- 历史实验报告与导航仿真资料未随本仓库发布，因此旧文档中的部分链接不会在此仓库内可用。
