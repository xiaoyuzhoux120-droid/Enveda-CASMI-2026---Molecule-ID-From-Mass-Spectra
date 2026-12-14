# 第四轮：cell 21/22 的 F2–F4 与 guarded“不会降低 MRR”断言核查（2026-12-14）

起点：commit 52e4cba 和 `reports/frp5_overlay/layer_review/LAYER_REVIEW.md`。

**真实数据状态：** 容器里没有比赛数据、没有挂载库、没有 Kaggle 令牌。本轮**没有任何真实数据上的新结果**。
- me8ldr 分支已有的真实离线校准只覆盖 cell 27 overlay，不覆盖 cell 21/22。
- 所以 cell 21/22 的改动只交付校准入口，**均未实测**。

下面的“复现”都是在**真实 cell 源码**上做的：从冻结的 0.495 notebook 中取出原文，在桩环境里执行，输入为手工小样本（`tests/test_frp5_cell_patches.py`）。

## 1. 逐项结论

| 项 | 复现 | 处理 | 与冻结 baseline 的行为差异 |
|---|---|---|---|
| F2：cell 22 会把不可解析的 SMILES 和评分口径重复的条目写进列表 | **已复现**。<br>CUSTOM `CCO;CCN;OCC` → 原版输出 `CCO;CCN;OCC`，CCO 与 OCC 同为 LFQSCWFLJHTTHZ，cell 38 重复断言失败。<br>`C1CC` 也会被原版保留 | **可回退修复**：开关 `PXM_F2_FILTER`。<br>在所有补位之后，去掉身份为空或重复的条目，不再补位；若全部被去掉，则保留原列表。<br>报告字段 `f2_removed_duplicates` / `f2_removed_unparseable` | 开关关闭或输入干净时，输出逐字节一致（已测）。<br>只有原版会让 cell 38 失败的列表才会改变 |
| F3：cell 21 质量先验不认识失水加合物 | **已复现**。只有 `[M-H2O+H]+` 谱的分子不在 `MASS_PPM` 中 | 补丁 `MASS_WATER_ADDUCTS` 已实现并有测试，开启后葡萄糖在 1 ppm 内，山梨醇被罚。<br>**明确排除，不进任何变体**：它会移动第 1 名（cell 24 规则），而 ppm 带是在其他加合物上测得的，没有校准 | 无（默认关闭） |
| F4：cell 22 LOTUS 索引只看每个分子第一张谱的中性质量 | **已复现**。第一张谱 nm 为 NaN、第二张为 180.06339 时，原版不补位 | **可回退修复**：开关 `PXM_F4_FIRST_FINITE_NM`。取第一个有限的 nm；第一张谱有限时与原版相同 | 只影响第一张谱 nm 非有限的分子；新候选只追加在已有条目之后（已测：`CCO;CCN;GLUCOSE;FRUCTOSE`） |

**变体：** 新增 `cell22fix_resilient`，改动 cell 22（F2 + F4）和 cell 38（韧性检查）。其余 code cell 与 0.495 原版逐字节一致，见 `variants/manifest.json`。

**有条件结论：**
- F2/F4 在 cell 22 输出处不降低 MRR。
  - F2 去掉的条目永远不可能得分。
  - F4 只在末尾追加。
- 下游 FR 3-25 和邻居网络层会在每个列表内做 z 分数，增删条目可能改变其他条目的相对名次，所以**全流程不降低 MRR 无法证明**。
- F2 的主要价值是去掉一条“整次提交无分数”的路径；0.495 那次重跑没有触发这条路径。

## 2. guarded“不会降低 MRR”是否成立

结论：**原断言过强，已改为有条件结论**。并做了两处加固，代码在 `kaggle_frp5/overlay_v2.py`。

### 2.1 发现的问题

| 问题 | 验证 | 处理 |
|---|---|---|
| 守卫用 `ExactMolWt(mol)` 计算参考结构质量。带电或成盐的写法，例如 `C[NH+](C)C`、乙酸钠，会得到错误的中性质量；而评分口径会把它们算作同一结构 | RDKit：`C[NH+](C)C` 与 `CN(C)C` 的 IK14 相同；旧质量为 60.0808，中性质量为 59.0735。<br>旧守卫会拦下正确答案 | 改为“取最大片段 → 去电荷”后再算 ExactMolWt。<br>测试覆盖：质子化形式、盐、季铵 `[M]+`（74.096426，在容差内） |
| 加合物标签错误时（例如实为 [M+Na]+ 却标为 [M+H]+），守卫会拦下正确的参考 | 测试 `GuardConditionTests` 明确记录了这一代价情形 | 无法在代码里消除。<br>用 `adduct_mass_calibration.py` 的 `outside_guard` 在 train 上量化其上界 |
| 无法解析的参考 SMILES 会被原版提升到第 1 名，而它永远不可能得分 | 原版 `best_match` 选中 `C1CC`；guarded 跳过它，选中咖啡因 | guarded/entropy 预设加 `require_parseable=True`；审计字段 `unparseable_skipped_pairs` |

### 2.2 现在的有条件表述

守卫只有在以下情况之一时，才会拦下一个本可得分的提升：
- (a) 查询的加合物标签错误；
- (b) 前体误差超过 20 ppm + 0.005 Da；
- (c) 评分把中性最大片段质量不同的结构算作同一答案。

去重只在原版会留下评分口径重复（cell 38 会让整次运行失败）时与原版不同。

其余情况下，guarded 与原版输出相同，`baseline` 预设仍与原 cell 27 逐字节一致。下游层的重排同样适用于这里，所以这也是 cell 27 输出处的结论，不是全流程的结论。

## 3. 挂载数据环境的校准入口（未实测）

`kaggle_frp5/calibration/casmi26-frp5-overlay-calibration-20261214.ipynb`：CPU，关闭互联网，只读，不写提交文件。

- **cell 3（第三轮已有）**：overlay 校准。守卫误拦率等于 `as_is` 情形下 `cosine` 与 `cosine_guard` 正确提升率之差。
- **cell 4（新增）**：`adduct_mass_calibration.run`。在 enveda-180 谱上，按加合物输出“标签推出的中性质量 − 分子式质量”的 ppm 分位数，以及两个比例：
  - `outside_guard`：误差超出守卫容差的比例，是守卫代价情形 (a)(b) 的上界；
  - `outside_free`：|ppm − (−1.5)| > 3 的比例，即 cell 21 会惩罚真实结构的比例。
  - 判读：若失水加合物的 `outside_free` 明显高于 [M+H]+，就继续保持 F3 关闭。
- 该入口不用任何候选或模型，不存在泄漏路径。
- 只用手工 train 测过；**真实 train 上未运行**。

## 4. 测试证据（本容器，真实执行）

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m unittest discover -s tests
```

结果：93 项 OK（skipped=1：`No prepared data`）。第三轮为 83 项。

新增测试：
- `tests/test_frp5_cell_patches.py`：
  - F2 重复 / 不可解析；
  - 开关关闭时逐字节一致；
  - F4；
  - cell 21 的 F3；
  - 加合物校准（手工 train）。
- `tests/test_frp5_overlay.py::GuardConditionTests`。
- `tests/test_frp5_variants.py`：`cell22fix_resilient` 只改 22、38 两个 cell，且 cell 22 等于“开关 + 补丁”；cell 21 未启用 F3。

所有数字都来自手工小样本，**不是比赛分数，也不代表比赛提升**。

## 5. 下一步（由你决定是否执行）

1. 在 Kaggle CPU 上手动运行校准 notebook，把 `overlay_calibration/` 和 `adduct_mass/` 放到 `reports/frp5_overlay/real/`。
2. 若守卫误拦率约为 0，且 `outside_guard` 很低，guarded 系列才算有真实依据。
3. `cell22fix_resilient` 风险最低。它只在原版会失败或会漏补 LOTUS 的分子上与原版不同，但同样没有榜单结果。
