# 第二轮工程补齐（2026-12-14，分支 `claude/admiring-davinci-yaiw3i`）

> **所有数值均来自合成数据（`data_synthetic/`，有 `SYNTHETIC.json` 标记），只用于检验管线是否跑通、是否可复现，不能当作比赛提升证据。**
> 本轮没有真实数据，也没有 Kaggle 凭据。没有创建 Kaggle 运行，没有提交预测，没有使用付费算力，没有改动 main。

## 1. 冻结神经配方接入统一入口（`casmi_exp/neural.py`）

- 新方法 `neural_recipe`（`method.params.recipe` 指向配方文件）支持两种格式：
  - `final_selection.json`：走 `casmi_ml.inference.predict`；
  - `deployment_recipe.json`：走 `casmi_ml.secondary_inference.predict`。
  两个入口都原样调用，未做修改。
- 训练/验证按分子隔离：运行前 `check_isolation` 用 `casmi_ml` 的切分规则（SHA256("42:"+inchikey14)，NP 示例分子归 diagnostic）重算每个查询分子的切分。
  - 只要有查询分子落在 checkpoint 的训练切分里，就直接报错，例如 `176 of 200 query molecules fall in the checkpoint training split(s) ['train']`。
  - 训练切分的取值顺序：
    1. 配方里声明的 `training_splits`；
    2. selection 格式取 `['train']`，若 final refit 则取 `['train','dev']`；
    3. deployment 格式保守取 `['train','dev']`。
  - 结果写进 `metrics.json` 的 `isolation`，包括各切分的分子数，以及查询切分是否被用来做过选择。
- 记录内容（`metrics.json → method_provenance`）：
  - 配方本身：配方文件 sha256、配方配置 sha256；
  - 每个 checkpoint：路径、sha256、family、架构、epoch、`config_sha256`、`preprocessing_sha256`（特征）、`split_seed`、`final_refit`。
  - 配方中的 `checkpoint_sha256s` 与实际文件不一致时报错；checkpoint 缺失时报错，并说明它不在仓库里。
- 与检索方法使用同一查询集和同一指标：`data_stats.query_set_sha256` 由查询分子和谱内容计算。同一配置下，retrieval、legacy_hybrid、neural 三者的哈希必须相同（测试 `test_neural.py` 会检查）。
- 合成冒烟：
  - `python -m casmi_exp neural-smoke` 只接受带标记的数据，输出路径必须包含 `synthetic`。它训练一个 3 epoch 的 metadata 模型，写出两种格式的配方。
  - `configs/exp/suite_neural_smoke.json` 在 known/unknown holdout 上并排比较它与检索方法。

## 2. 真实数据一键审计 + 离线验证（`python -m casmi_exp real-audit`）

| 检查 | 实现 |
|---|---|
| 数据 schema | `offline_audit.SCHEMA`：缺失的必需列、类型不符、多余列 |
| 文件 hash | 全文件 sha256（大文件可用 `--hash-limit` 只哈希前 N 字节，报告里会注明） |
| 重复谱泄漏 | 跨来源字节级相同的谱、NP 示例谱在别处的副本、同谱不同标签、测试谱与训练谱完全相同 |
| known/unknown 分组 | 训练：各分子谱数、NP 分子能否走 known；测试：精确同谱 / 窗口内有候选 / 窗口无结构 / 中心质量不可解析 |
| 结构标识规范 | rdkit 重算 SMILES→InChIKey 前 14 位并与标签比对；没有 rdkit 时明确标为 `skipped` |
| 确定性排序 | 默认 argsort 与稳定 argsort 置换的哈希、平局数量；另外跑 legacy_hybrid 默认与 `deterministic`，比较名次变化 |
| 离线验证 | 只用 train.parquet：known/unknown dev，NP 副本去除/保留；每个 `--recipe` 在 holdout 上做 neural 与 legacy_hybrid 配对。**不写提交文件** |
| 真实/合成分目录 | 结果强制写到 `<out-root>/real/…` 或 `<out-root>/synthetic/…`；混用时直接报错（见第 4 节） |
| 缺文件 | `MissingInputs`：逐项列出缺失文件、已搜索的路径和获取方式，退出码 2 |

- 合成数据不带 `--synthetic-smoke` 会被拒绝；真实数据带 `--synthetic-smoke` 也会被拒绝。
- `casmi_exp/offline_audit.py` 自包含，只依赖 numpy/pandas/pyarrow，rdkit 可选，可单独复制到 Kaggle。
  - 其中的质量表、加合物解析器、谱签名与仓库代码逐项对拍（`tests/test_offline_audit.py::ParityTests`）。
  - `legacy_record_masses` 与 `baseline.load_candidates` 的输出逐元素一致。

## 3. 边界行为（手工可核对小样本，`tests/test_edge_cases.py`）

以葡萄糖 C6H12O6（180.063388）、乙醇、槲皮素为例：

| 场景 | 历史代码实际行为 | 新代码 |
|---|---|---|
| `[M-H]-`、`[M+Cl]-` | 在 legacy 表内，正确 | 通用解析器结果相同 |
| `[M+2H]2+`、`[M-2H]2-`、`[2M+H]+` | **不在 legacy 表**，中心质量 = 0 → 没有候选 → 回退列表 | 正确解析（例：葡萄糖 `[M+2H]2+` m/z 91.03897 → 中性 180.06339） |
| 无法解析（`M+H`、`[M+H]`、`[M+Xx]+`、`''`、None、`[M+H]0+`、`[0M+H]+`、尾部垃圾） | legacy 静默得到 0 | 返回 None/NaN，状态 `unparseable`；分析中标为 `legacy_zero_center_molecules` / `unsupported_adduct`，**不会静默给 0** |
| 35 ppm 边界 | ±34.5 ppm 在窗内，±35.5 ppm 在窗外（正、负、2+ 都验证过） | 同 |
| 预筛下限 | legacy 预筛只用 35 ppm，**没有 0.006 Da 下限**：+0.004 Da 的乙醇在小质量处被剪掉 | `retrieval` 默认 `prefilter_floor=True` 能找到；设为 False 时复现 legacy |
| 同分排序 | baseline 默认按输入顺序（`np.argsort` 不稳定） | `deterministic=True` / retrieval 默认按 InChIKey 排序；`tie_break='none'` 复现输入顺序 |
| 空候选 | legacy 给回退列表；`load_candidates(lib, [])` 抛 IndexError | retrieval 返回 []；指标记为 rank 0 |
| 缺失字段 / 峰长度不一致 | `baseline.vectorize` 抛 IndexError，或广播出错 | runner 默认报错（`malformed query rows`）；`protocol.bad_rows=drop` 时丢弃并写 `dropped_query_rows.csv` |
| 中心质量状态 | 无 | `ok` / `partial` / `unparseable` / `inconsistent`（离散度 > 2×窗口），写入误差分组列 |

历史脚本的默认行为没有改；上表“新代码”列都在 `casmi_exp` 中，或是默认关闭的参数。

## 4. 真实与合成结果强制分目录（`casmi_exp/runlog.py`）

- `data_kind`：判断数据是否合成。
  - 数据文件旁有 `SYNTHETIC.json` → synthetic。
  - `ingest_lib` 以 `synth-` 开头但没有标记 → 报错。
  - 其余 → real。
- `kind_directory`：所有运行、对比、套件、审计都写到 `<root>/<kind>/`。下列情况直接报错：
  - real 路径中出现 `synthetic`；
  - synthetic 路径中出现 `real` / `real_*` / `real-*` 目录；
  - train/test/external 的数据类型不一致；
  - 对比的运行混用了 real 和 synthetic。
- 第一轮的 `reports/exp_20261214_synthetic/runs/<run_id>` 是旧布局，未加 kind 子目录。保留原样，不重写。

## 5. 测试命令、跳过原因、依赖版本

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m unittest discover -s tests
```

- 结果（提交 `614ba57`，干净工作树）：**68 项，OK (skipped=1)**，约 30 秒。
  - 新增测试文件：`test_edge_cases.py` 12 项、`test_neural.py` 4 项、`test_offline_audit.py` 9 项。
- 唯一的跳过：`tests/test_ml.py::test_real_manifest_no_leakage`。
  - 原因字符串：`No prepared data`。
  - 触发条件：`artifacts/experiment/manifest.json` 不存在。这个文件只有在真实数据上运行 `python -m casmi_ml.experiment prepare` 后才会生成，本容器没有真实数据。
- 单独运行某一个测试文件：

```bash
.venv/bin/python -m unittest tests.test_edge_cases tests.test_neural tests.test_offline_audit
```

依赖版本（`.venv`）：

| 依赖 | 版本 |
|---|---|
| Python | 3.12.3 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| pyarrow | 26.0.1 |
| rdkit | 2026.09.3 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| torch | 2.15.0+cu132（来自 CPU 索引，没有 GPU） |
| matplotlib | 3.11.2 |

- 机器：4 CPU。
- 环境中的兼容性修正：`casmi_ml/data.py` 的 `sort_values(..., inplace=True)` 改成赋值写法，行为不变，只为消除 pandas 3.1 的弃用警告。`casmi_exp/metrics.py` 中的 join 后缀写法改为 merge。

## 6. 干净提交重跑证据（提交 `614ba57`，`git dirty: False`）

两次重跑的 `environment.json` / `audit_manifest.json` 都记录了 commit `614ba57` 且 `dirty: False`。

### 6.1 神经冒烟套件

```bash
python -m casmi_exp suite configs/exp/suite_neural_smoke.json
```

- 6 次运行，耗时 32 秒。
- 输出：`reports/neural_smoke_20261214_synthetic/synthetic/`，对比结果在 `compare_known|compare_unknown/synthetic/`。

| 运行（合成，holdout，n=200） | MRR@25 | 95% CI | top1 | 查询集哈希 |
|---|---|---|---|---|
| known-retrieval | 0.7640 | [0.714, 0.805] | 0.665 | 1e1e0d555c19 |
| known-legacy_hybrid | 0.7843 | [0.740, 0.822] | 0.665 | 1e1e0d555c19 |
| known-neural_selection | 0.7745 | [0.727, 0.813] | 0.670 | 1e1e0d555c19 |
| known-neural_deployment | 0.7686 | [0.723, 0.810] | 0.650 | 1e1e0d555c19 |
| unknown-legacy_hybrid | 0.2736 | [0.254, 0.295] | 0.000 | 75f3f8b696b4 |
| unknown-neural_selection | 0.3412 | [0.303, 0.383] | 0.130 | 75f3f8b696b4 |

- 隔离检查结果：holdout 183 个分子，diagnostic 17 个，`query_split_used_for_selection=false`。
- checkpoint sha256 前缀 `9df807c2…`。这是合成数据上 3 个 epoch 的冒烟模型，产物在 gitignore 的 `artifacts/` 中。

### 6.2 real-audit 合成冒烟

```bash
python -m casmi_exp real-audit --data-dir data_synthetic --external data_synthetic/coconut_structures.parquet --out-root reports/audit --max-query-molecules 200 --recipe artifacts/neural_smoke/synthetic/selection.json --synthetic-smoke
```

- 耗时 67 秒。
- 输出：`reports/audit/synthetic/audit_20261214T054018Z/SYNTHETIC_SMOKE_AUDIT.md`。

关键结果（合成）：

| 项目 | 结果 |
|---|---|
| 训练集重复谱 | 1,606 条，全部跨来源 |
| NP 示例谱在别处有副本 | 742 / 1,701 |
| NP 副本泄漏：保留 − 去除 | MRR +0.311 [0.255, 0.368]（0.9175 对 0.6066） |
| 加合物不在 legacy 表 | train 1,582，test 86 |
| legacy 中心质量不可解析的测试分子 | 8 个 |
| 确定性：known | 200 个分子中 15 个完整列表变化，top1 变化 0 |
| 确定性：unknown | 23 个完整列表变化，top1 变化 2 |
| 结构键不一致 | 0 |

### 6.3 可复现性

- 两次重跑的全部数值都与提交前在 scratchpad 中的运行逐位一致：
  - 相同的 MRR；
  - 相同的查询集哈希；
  - 相同的 checkpoint sha256。
- 这说明结果不依赖未提交的改动。

## 7. Kaggle 手动审计 notebook

- `kaggle_audit/casmi_offline_audit.ipynb` 由 `python -m casmi_exp build-kaggle-notebook` 生成，使用说明见 `kaggle_audit/README.md`。
- 内容：只读审计，不联网，不读凭据，不生成或提交预测。测试会检查 notebook 中不出现以下字符串：`competitions submit`、`kaggle.json`、`KAGGLE_KEY`、`submission.csv` 和任何 URL。
- 需要**你手动**在已有的 Kaggle 环境（CPU）中挂载数据后运行。我没有创建任何 Kaggle 运行。

## 8. 未验证事项

1. 以上数值都没有在真实数据上验证。真实数据的分布、加合物构成、重复谱比例都可能完全不同。
2. 仓库里没有任何真实的冻结 checkpoint（`artifacts/` 不入库）。真实配方能否通过 sha256 校验和隔离检查，要等放入后用 `real-audit --recipe …` 确认。
   - 如果真实 checkpoint 用 train+dev 做过 final refit，dev 不能再用作查询集，只能用 holdout。
3. deployment 格式没有声明训练切分时，保守视为 `['train','dev']`。如果真实配方的实际切分不同，应在配方里显式声明 `training_splits`。
4. Kaggle notebook 只在本地用合成数据做过等价验证（相同源码，测试保证同步），没有在 Kaggle 上实际运行。
5. 合成数据中的 legacy 与 extended 加合物差异、NP 副本泄漏的幅度，不代表真实数据中的幅度。
