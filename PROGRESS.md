# PROGRESS — 统一实验与误差分析流水线（分支 claude/admiring-davinci-yaiw3i）

> 每阶段更新。恢复时先读本文件末尾“下次从哪里继续”。

## 阶段 0：环境（2026-12-14）
- 命令：`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-ml.txt matplotlib pytest && uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu`
- 现有测试：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m unittest discover -s tests` → 30 项，OK（1 skipped）。
- 数据：容器内无 `data/`、无 COCONUT/PubChemLite 数据、无 Kaggle 凭据 → **真实数据不可用**；全部运行使用 `casmi_exp/synthetic.py` 生成的合成数据（目录内有 `SYNTHETIC.json` 标记）。

## 阶段 1–2：审计 + 统一入口（进行中）
- 新包 `casmi_exp/`：config / runlog / data / methods / metrics / analysis / plots / runner / synthetic / audit。
- 冒烟结果（合成，600 分子，known/all，300 查询分子）：retrieval 与 legacy_consensus MRR 均为 0.9011（逐分子一致待测试确认）。
