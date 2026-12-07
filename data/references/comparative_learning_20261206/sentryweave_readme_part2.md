Contents of https://github.com/yelle233/SentryWeave/blob/820ab0716d780ffa923aa35ccd21dee98e671970/README.md:
3.11 ms · p95 = 17.10 ms · mean = 6.74 ms(挂载 v2 IQL:p50 = 4.76 ms · p95 = 19.48 ms) | 2 Hz(500 ms 预算)纯核心单核 CPU 1.35%(+v2 IQL 1.67%)· 峰值堆内存 3.70 MiB(+v2 IQL 4.90 MiB) |
| DecisionEngine.step 单步耗时(rmuc2026) | 28×15 m · 62 障碍/禁区 · 113 可见图角点 | p50 = 2.99 ms · p95 = 10.46 ms · mean = 4.54 ms · max = 29.29 ms(建图 45.14 ms) | 2 Hz 纯核心单核 CPU 0.91% · Python 峰值堆内存 2.05 MiB |
| DecisionEngine.step 单步耗时(demo) | 20×12 m · 1 障碍 · 4 可见图角点 | p50 = 0.98 ms · p95 = 1.56 ms · mean = 1.06 ms · max = 2.17 ms(建图 0.28 ms) | 2 Hz 纯核心单核 CPU 0.21% · Python 峰值堆内存 1.30 MiB |
| 纯 NumPy 策略前向推理(BC / IQL v2 走位+姿态联合输出) | MLP 85 → 128 → 128 → 6(v1 73→2 为 6.4 / 17.8 μs) | P 核 7.0 μs · E 核 20.6 μs | 导出模型 actor.json 575 KB(v1 为 535 KB)· 零深度学习框架依赖 |
| 纯 NumPy 策略前向推理(Decision Transformer v2) | 85 → 6, context=8, 2 层因果自注意力 | P 核 0.30 ms (297.7 μs) · E 核 0.73 ms (732.0 μs) | 导出模型 actor.json 2.73 MiB (2790.3 KiB) · 零深度学习框架依赖 |
| ROS 2 Jazzy decision 在线节点(2 Hz + 受击瞬时触发) | 含 WorldState 解码、2027 姿态 0x0120 / 小陀螺发布与 JSONL 轨迹 | 稳态 2 Hz(含每 2s 受击即发实测 2.4 Hz) | 单核 CPU 3.7%–4.4% · 常驻内存 RSS 77.6–78.9 MiB |

在本机复现单步耗时基准并重新生成性能图:

```
.venv/bin/python tools/benchmark_decision.py --out benchmarks/decision-latency.json .venv/bin/python tools/plot_benchmarks.py
```
## 场地语义参数化与红蓝自动镜像

SentryWeave 将“场地哪里是什么”与“机器人可以走到哪里”严格分离,内置三套可直接使用的配置:

* RMUC 2027 默认赛场(28×15 m,75 凸障碍 + 2 规则禁区,含敌方前哨破损后的纵深跟进控区 enemy\_front):tactics\_rmuc2027.yaml + field\_rmuc2027.yaml
* RMUC 2026 赛场(28×15 m,57 凸障碍 + 5 规则禁区,含 enemy\_front 跟进区):tactics\_rmuc2026.yaml + field\_rmuc2026.yaml
* 轻量参考演示场(20×12 m):tactics.yaml

核心能力:

1. 语义不锁死移动空间:场地文件中的 points 只是可选偏好点而非白名单;每周期根据友军推进、敌方突袭与区域几何,在连通自由空间内动态生成拦截、扇形布防、侧后支援、控区与补给恢复候选点,并可自动生成 Nav2 KeepoutFilter 规则禁区掩码。
2. mirror: auto 红蓝一键切换:只需以红方视角编写一份场地文件,传入 own\_team:=BLUE 时自动绕场地中心 180° 镜像所有几何语义与禁区掩码,并自动推导哨兵官方编号(RED -> 7、BLUE -> 107)。离线 RL 通过 rl\_mirror:=auto 红蓝通用;可选 HMM 意图模型与效用权重若遇到镜像后 map\_fingerprint 不一致,不会中断节点,而是自动安全回退至规则模式并记入 policy\_info.model\_fallbacks。
3. 可选目标点发布范围 goal\_scope(红蓝自动适配):支持在战术 YAML(顶层或 parameters:)、load\_config(..., goal\_scope=...) 或 ROS 2 Launch 参数 goal\_scope:=... 中按实车爬坡能力与战术纪律一键限制目标范围(越界候选与越界 RL 子目标统一以 OUTSIDE\_GOAL\_SCOPE 拒绝,同时同步写入 Nav2 keepout.pgm 掩码):
   
   * full(默认):全场合法连通区域均可发布目标(含敌方前哨 enemy\_outpost 与纵深推进区 enemy\_front);
   * own\_half\_and\_highland:仅限己方半场与高地区域(central\_highland 等名称含 highland 的区域),不过中线深入敌方腹地;
   * own\_half:严格限制在己方半场平地且不上高地(自动排除高地多边形/圆形区域,贴界区域候选点自动投影回己方半场连通自由栅格)。
4. 上车前静态几何与连通性校验 CLI(sentry-field):一键校验凸多边形合法性、建筑完整性、中心对称公差以及所有区域/偏好点在 0.1 m 膨胀自由栅格上的四连通可达性。

## 快速开始

支持环境为 Ubuntu 24.04、Python 3.12、ROS 2 Jazzy。纯 Python 决策、场地校验与离线学习无需安装 ROS;Docker 镜像已内置完整 ROS 2 Jazzy 与测试环境。官方赛事数据库、训练权重与预构建镜像不随源码分发,均通过下方命令可复现生成。

### 1. 纯 Python 场地校验与轻量仿真回放(无需 ROS / GPU)

```
git clone https://github.com/yelle233/SentryWeave.git cd SentryWeave python3 -m venv .venv .venv/bin/python -m pip install -e '.[dev]' .venv/bin/python -m pytest tests -q # 同时校验 RMUC 2027 / 2026 红蓝双边场地几何、镜像一致性与自由空间连通性 .venv/bin/sentry-field src/sentry_bringup/config/tactics_rmuc2027.yaml --own-team RED .venv/bin/sentry-field src/sentry_bringup/config/tactics_rmuc2027.yaml --own-team BLUE # 运行进攻机会与基地威胁并存的轻量运动学场景并回放决策轨迹 .venv/bin/sentry-train simulate \ --scenario conflict --seed 101 --duration 30 \ --trace artifacts/demo/conflict.jsonl .venv/bin/sentry-train replay --trace artifacts/demo/conflict.jsonl
```
### 2. 启动 ROS 2 Jazzy 决策链与接入自有导航栈

构建容器镜像(或在本机已安装 Jazzy 工作区执行 colcon build --symlink-install && source install/setup.bash):

```
docker build -t sentryweave:main -f docker/Dockerfile . # 方式一(默认):对接标准 Nav2 Action,内置 executor 独占目标生命周期 + velocity_guard 门控 nav_cmd_vel -> cmd_vel # 默认加载 RMUC 2027 配置;传 own_team:=BLUE 自动完成 180° 场地镜像并推导 self_id=107 # 可选传 goal_scope:=full | own_half_and_highland | own_half 限制目标发布与禁区掩码范围 docker run --rm -it sentryweave:main bash tools/ros_exec.bash \ ros2 launch sentry_bringup decision.launch.py own_team:=BLUE goal_scope:=own_half_and_highland # 方式二 / 三:关闭内置 Nav2 执行器与速度门控,对接自有 PoseStamped 规划器或直接订阅 /sentry/tactical/task docker run --rm -it sentryweave:main bash tools/ros_exec.bash \ ros2 launch sentry_bringup decision.launch.py \ own_team:=RED goal_scope:=full enable_executor:=false enable_velocity_guard:=false
```

若外部 Nav2 未开放 compute\_path\_to\_pose 或全局代价图膨胀半径小于 robot\_radius,可在方式一附加 check\_path\_before\_navigate:=false 跳过发单前路径预检(目标点合法性与禁区掩码依然生效)。完整接线表、PoseStamped 桥接节点代码与排障清单见 接入自有导航栈指南 与 实车上车教程。

### 3. 训练离线强化学习策略与影子模式上车

离线训练使用独立虚拟环境 .venv-rl(以下为 CUDA 12.8 示例,CPU 安装见 入门教程,完整算法与 FQE 说明见 离线强化学习):

```
python3 -m venv .venv-rl .venv-rl/bin/python -m pip install torch==2.9.1 \ --index-url https://download.pytorch.org/whl/cu128 .venv-rl/bin/python -m pip install -e '.[dev,rl]' .venv-rl/bin/sentry-rl fetch --out artifacts/rl/raw .venv-rl/bin/sentry-rl build \ --db artifacts/rl/raw/extracted/rmuc_2026_region_dataset.sqlite \ --out artifacts/rl/dataset --roles mixed --horizon 5 --seed 29 .venv-rl/bin/sentry-rl train \ --data artifacts/rl/dataset --algorithm bc --roles infantry \ --steps 30000 --batch-size 512 --seed 7 --device auto \ --out artifacts/rl/runs/bc-seed7 .venv-rl/bin/sentry-rl train \ --data artifacts/rl/dataset --algorithm iql --roles infantry \ --init-actor artifacts/rl/runs/bc-seed7/actor.json \ --steps 30000 --batch-size 512 --seed 7 --device auto \ --out artifacts/rl/runs/iql-seed7 .venv-rl/bin/sentry-rl evaluate \ --data artifacts/rl/dataset \ --actors artifacts/rl/runs/bc-seed7/actor.json artifacts/rl/runs/iql-seed7/actor.json \ --out artifacts/rl/evaluation
```

将导出的纯 NumPy actor.json 挂载到无 PyTorch 的车端运行镜像(默认 tactics\_rmuc2027.yaml 同为 28×15 m 场地,无需开启 rl\_allow\_transfer;建议先以 rl\_blend:=0.0 影子模式上车验证,再切 rl\_blend:=0.25 受约束混合;仅在 20×12 m 演示配置 tactics.yaml 上实验时需另传 rl\_allow\_transfer:=true):

```
docker run --rm -it \ -v "$PWD/artifacts:/ws/artifacts" \ sentryweave:main bash tools/ros_exec.bash \ ros2 launch sentry_bringup decision.launch.py \ own_team:=RED \ rl_model:=/ws/artifacts/rl/runs/iql-seed7/actor.json \ rl_blend:=0.0 rl_mirror:=auto \ trace_path:=/ws/artifacts/live/shadow.jsonl
```
## 项目目录与文档索引

```
SentryWeave/ ├── src/ │ ├── sentry_core/ # 零 ROS 依赖的多源融合、缺失降级、动态候选、效用仲裁、纯 NumPy 推理与场地校验 │ ├── sentry_training/ # HMM / BC / IQL / DT 离线训练、评测、轻量运动学仿真与轨迹回放 │ ├── sentry_interfaces/ # 强类型战术输入输出 ROS 2 消息定义 │ ├── sentry_ros/ # 世界模型、决策、Nav2 执行器与单调时钟速度门控节点 │ └── sentry_bringup/ # Launch 启动开关、RMUC 2027/2026 场地语义与战术配置、Nav2 参考配置 ├── tests/ # 核心单元、缺失信息矩阵、场地校验、图表数据驱动、文档完整性与 ROS 集成测试 ├── tools/ # ROS 环境包装、单步决策耗时基准测试与纯数据驱动性能绘图脚本 ├── benchmarks/ # 机器可读的离线评测、单步耗时与机载开销汇总 JSON(不含原始对局回放) ├── integrations/ # 上游参考版本固定与许可证记录 ├── docs/ # 接口规范、自有导航接入、实车教程、架构、实验与动图资产 └── docker/ # ROS 2 Jazzy 构建与测试镜像
```

| 分类 | 文档入口 | 内容概要 |
| --- | --- | --- |
| 上手与实车接入 | 入门教程 | 环境搭建、纯 Python 仿真、离线训练、Docker Jazzy 运行与在线回放全流程 |
| 上手与实车接入 | 开放输入输出接口与缺失降级规范 | 2027 常规裁判 vs 雷达信息波真值表、SentryRefereeCmd (0x0120)、chassis/spin、7 维缺失降级与桥接代码 |
| 上手与实车接入 | 接入自有导航栈指南 | Nav2 Action、PoseStamped 话题桥接、直接消费 TacticalTask 三种接线模式、TF/小陀螺约定与排障清单 |
| 上手与实车接入 | 实车上车教程 | 赛季场地标定与 sentry-field、台架 0x0120/小陀螺/掉线演练、四阶段安全上车与日志体检 |
| 设计与算法 | 系统架构 | 模块边界、双时钟隔离、PosturePolicy/SpinPolicy、动态候选点生成、防抖状态机与执行器所有权协议 |
| 设计与算法 | 离线强化学习 | v1(73 -> 2)与 v2(85 -> 6 联合导航—姿态)数据合同、BC / IQL / DT 训练、纯 NumPy 导出与只细化安全包络 |
| 设计与算法 | 学习基线 | 可解释六维规则效用、队友意图 HMM 拟合、闭环效用权重调优与双边 map\_fingerprint 说明 |
| 运维与参考 | 部署指南 | 节点参数速查、命名空间与 TF 重映射、禁区掩码生成及故障复位参考 |
| 运维与参考 | 实验基线 | 独立轨迹测试、FQE、受约束闭环、机载单步耗时/内存基准与 Arena-1 RMUC 2027 雷达掉线对照实验 |
| 运维与参考 | 参考资料 | 相关论文、ROS 2 / Nav2 官方文档与上游参考索引 |

## 开发与贡献

```
.venv/bin/ruff check src tests tools .venv/bin/python -m pytest tests -q
```

离线学习训练测试需安装 .[rl],ROS 2 集成测试需在已构建并 source 的 Jazzy 工作区(或 sentryweave:main 容器)中运行;GitHub Actions CI 分别验证纯 Python 核心、CPU PyTorch 训练与 ROS 2 Jazzy 容器全量套件。欢迎提交 Issue 或 Pull Request,开发规范与提交要求见 CONTRIBUTING.md。

## 许可证与致谢

本项目源码采用 Apache License 2.0 开源许可证发布。第三方源码参考、赛事场地、公开数据集与商标权利说明见 THIRD\_PARTY\_NOTICES.md。

项目参考并感谢:

* RM-Arena · Arena-1(https://github.com/RM-Arena/Arena-1):本决策系统的 RMUC 2027 多局面闭环验证与雷达丢包鲁棒性仿真测试均使用 Arena-1 完成,衷心感谢 RM-Arena 团队为 RoboMaster 社区开源共享高质量仿真测试平台与规则场地数据(Arena-1 适用其非商业学习许可证 1.0,其源码与资产不随本 Apache-2.0 仓库分发)
* BNBU Navigator Team · RMUC-OfflineRL
* ROS 2 Navigation2 (Nav2)

SentryWeave 是独立项目,不代表 RoboMaster 官方规则、认证或背书。

## Footer

© 2026 GitHub, Inc.You can’t perform that action at this time.
