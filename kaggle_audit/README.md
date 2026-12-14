# CASMI 2026 离线审计 notebook（手动在 Kaggle 已有环境运行）

`casmi_offline_audit.ipynb` 由 `python -m casmi_exp build-kaggle-notebook` 从
`casmi_exp/offline_audit.py` 自动生成（测试 `tests/test_offline_audit.py::NotebookTests` 保证二者同步）。

**它只做只读审计**：数据 schema、文件 sha256、重复谱泄漏（跨来源/NP 示例/测试==训练）、
known/unknown 分组、结构标识（InChIKey 前 14 位 ↔ SMILES，需 rdkit）、加合物可解析性、
确定性排序指纹。它**不**训练模型、**不**生成或提交预测、**不**读取 Kaggle 凭据、**不**联网。

## 手动运行步骤

1. 在 Kaggle 上打开你**已有**的 notebook 环境（CPU 即可，无需 GPU/付费算力），
   通过 "Add Input" 挂载比赛数据集与 COCONUT 外部结构表。
2. 上传 / 粘贴 `casmi_offline_audit.ipynb`，从上到下运行。
3. 默认在 `/kaggle/input` 下搜索 `train.parquet`、`test.parquet`、`coconut_structures.parquet`
   （每个必须恰好找到一个）。找不到或有多个副本时会抛出 `MissingInputs`，
   列出每个缺失文件、已搜索路径和获取方式；此时在最后一个单元格把 `data_dir`/`external` 改成显式路径。
4. 结果写到 `/kaggle/working/casmi_offline_audit/`：`audit.json`、`SUMMARY.md` 与各 CSV。
   下载回本地后放在 `reports/audit/real/...` 下（**不要**放进 synthetic 目录）。

## 本地等价命令

```bash
python -m casmi_exp.offline_audit --data-dir data --external data/coconut_structures.parquet --out reports/audit/real/offline_manual
```

或带离线验证（legacy/retrieval/可选神经配方，只计算 dev/holdout 指标，不写提交文件）：

```bash
python -m casmi_exp real-audit --data-dir data --external data/coconut_structures.parquet
```
