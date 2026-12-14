# 实验日志（casmi_exp，2026-12-14）

机器可读日志：`reports/exp_20261214_synthetic/runs/experiment_log.csv`（每次运行一行：配置哈希、git 提交、数据类型、指标、CI、耗时）。
下表所有运行均为 **合成数据**（`data_kind=synthetic`），代码提交 `9ff2166`，工作区干净（`git_dirty=False`）。环境：Python 3.12，numpy 2.5.5，pandas 3.1.2，rdkit 2026.09.3，scikit-learn 1.9.1，torch 2.15.0（CPU），4 核。

| 时间 (UTC) | 命令 | 结果 | 备注 |
|---|---|---|---|
| 04:3x | `uv venv ...; uv pip install ...`；`python -m unittest discover -s tests` | 30 项 OK（1 skipped） | 修改前基线 |
| 04:43 | `python -m casmi_exp synth --out data_synthetic --molecules 6000 --test-molecules 400 --decoys 3000` | 23,188 条谱；22 s | seed 7 |
| 04:46 | `python -m casmi_exp synth --seed 11 --out data_synthetic_s11 ...` | 同规模 | 数据随机性检验 |
| 04:4x | `python improved.py --data-dir data_synthetic --validation [--exclude-copies]` | enhanced dev 0.9106 → 0.5487；holdout 0.9378 → 0.6424 | 历史脚本在合成数据上直接跑通；F1 机制复现 |
| 04:5x | 发现 retrieval 与 legacy_consensus 有 14/504 名次差异 | 平局规则 + F3 预筛下限 | 加 `tie_break=key` 默认、`prefilter_floor`，之后 0/504 差异 |
| 04:5x | 历史方法确定性测试：打乱库与 COCONUT 行序 | baseline/hybrid 不变；improved 变化 | improved 增加内容级平局规则后不变 |
| 05:0x | `python -m casmi_ml.experiment prepare/train --architecture mlp --seconds 120`（合成，3 epoch） | 18 s；dev MRR 0.427 | 神经路径冒烟，产物在 scratchpad，未提交 |
| 05:1x | `python -m casmi_exp suite configs/exp/suite_synthetic.json` | 33 次运行，2 分 02 秒 | 最终版；与前两次运行逐数值一致 |
| 05:1x | `python -m casmi_exp paired --suite-runs ... --output reports/exp_20261214_synthetic/paired_differences.csv ...` | 见 CSV | 11 组配对差 |
| 05:1x | `python -m unittest discover -s tests` | 42 项 OK（1 skipped） | 含新增 12 项 |

关键数值（详见 `docs/EXPERIMENT_PIPELINE_20261214.md` 第 4 节）：known/dev consensus 0.7705、hybrid 0.7842（配对差 +0.0137 [0.0087, 0.0195]）；NP 协议副本保留/去除 0.9242/0.5956；unknown hybrid 0.2734；合成测试 hybrid 0.5558；消融 `adducts=extended` holdout +0.0175 [0.0079, 0.0286]。

未运行：任何真实数据实验（无数据、无凭据）；任何 Kaggle 操作。
