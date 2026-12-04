# 第三方来源与许可

## alphaRM-JAX 上游快照

- 仓库：`CaptainKAZ/alphaRM-JAX`
- 提交：`9f2489ce78e46f0e37a21e90d4b11a0a1a94c4d2`
- 许可证：Apache-2.0（原 `LICENSE` 保留在 `data/references/alpharm_jax_review/upstream/LICENSE`）
- 范围：`data/references/alpharm_jax_review/upstream/` 下为未修改的选取文件，包括 ONNX 演示、fixture 和配置。
- 校验：每个文件的 Git blob SHA1、SHA256 与来源说明见 `data/references/alpharm_jax_review_manifest.json`。

本仓库的 `rl_bt/alpharm_task_env.py`、`rl_bt/policy.py`、`rl_bt/rewards.py`、`rl_bt/reward_components.py`、`rl_bt/strategy_scenarios.py`、`rl_bt/temporal_policy.py` 以及 `scripts/` 下的训练与评估入口均为新增代码，不是上游原文件。上游快照未被修改；本地新增代码不代表 alphaRM-JAX 项目或其作者的观点。

## 规则资料

`data/rule_facts.json` 和 `data/rmul_rule_facts.json` 是从 RoboMaster UC／UL 公开规则中整理的结构化事实，仅用于离线决策计算，不构成官方规则解释或裁判系统实现。规则原文与官方资料未随本仓库发布。

## 其他

仓库不包含导航工程、地图、论文、比赛录像或队伍私有数据。若后续引入其他第三方代码或数据，应在此补充来源、版本和许可证。
