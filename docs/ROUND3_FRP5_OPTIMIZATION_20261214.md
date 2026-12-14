# 第三轮：围绕 0.495 最佳方案的误差分析与增量优化（2026-12-14）

分支：`claude/admiring-davinci-yaiw3i`。本轮没有改 main，没有合并，没有创建 Kaggle 运行，没有提交预测，没有读取凭据，也没有使用付费算力。

## 0. 结论摘要

- **最佳基线**：FRP5 notebook `xiaoyuzhoux120/casmi26-nightly-frp5-20261119`，公开榜 0.495，提交号 58552147。
  - 现已把它还原进本分支：`kaggle_frp5/baseline/`，并为每个 cell 记录了 sha256。
  - 分数和提交号来自其他分支的记录，本容器无法在线复核（Kaggle API 返回 401；本环境没有令牌）。
- **本容器既没有真实数据，也没有 checkpoint**，所以本轮**没有任何真实数据上的新分数**。
  - 现有的真实数据证据都来自其他会话在 2026-11-24/25 的离线实验和榜单记录（见第 2 节）。
- **新增改动**：在 0.495 notebook 上只改 1–2 个 cell 的 5 个变体，全部有手工小样本测试，全部默认可回退到基线：
  1. overlay 质量一致性守卫：不提升质量与查询中性质量不符的结构（保留；“不会降低 MRR”在第四轮改为有条件结论，见 `docs/ROUND4_CELL21_22_GUARD_20261214.md`）。
  2. overlay 按评分口径去重：同时避免 cell 38 断言失败导致整次运行无分数（保留）。
  3. overlay 改用加权熵 TAU 0.70（作为候选保留，需在真实挂载库上校准确认）。
  4. cell 38 韧性检查：所有层都成功时输出逐字节一致；有层失败时仍有分数（保留）。
  5. 组合变体。
- 这些变体**都没有榜单结果**。合成测试只证明行为正确，不代表比赛提升。

## 1. 最佳基线证据

| 项目 | 值 | 来源 | 核实状态 |
|---|---|---|---|
| notebook | `xiaoyuzhoux120/casmi26-nightly-frp5-20261119` | 分支 5xlavj `research/retrieval_rerank/REPORT.md`；yngla6 `docs/PHASE1_PROJECT_REVIEW.md` | 待核（无 Kaggle 访问） |
| 公开榜 | 0.495（约 125 个公开分子；单个分子从第 2 名升到第 1 名约 +0.004） | 同上；notebook cell 0 | 待核 |
| 提交号 | 58552147 | 5xlavj 报告 | 待核 |
| 同管线 + analog 层 | 58847301，公开榜 0.495（无变化） | me8ldr commit 9244d7e | 待核 |
| 同管线 + 重训 RR8 | 58847206，公开榜 0.486（−0.009） | 1l87sf commit 86b606f | 待核 |
| 当时榜首 | 0.554（2026-11-24） | yngla6 | 待核 |
| 代码 | `kaggle_frp5/baseline/casmi26-nightly-frp5-20261119.ipynb`，sha256 `9e1e1cfd…` | 由 me8ldr 分支 analog notebook（commit 9244d7e）去掉末尾 2 个 cell 还原 | analog 报告称其余 cell 与 FRP5 逐字节一致；本轮无法与 Kaggle 原版比对 |
| 模型与输入 | 神经打分器 `final_model.pt` `c08d2101…`；FR `fr_model.pt` `48881236…`；extlib `ext_meta/ext_mz/ext_in` `617e1472…/ff0e5fd0…/a47fe1d8…` | cell 38 中的 sha256 固定值 | 只能在 Kaggle 上运行时校验 |
| 隐藏测试 | 约 400 个分子、约 1,500 张 timsTOF 谱；公开榜约占 30% | 比赛页面（2026-11-24 读取） | — |
| 截止时间 | 最终提交截止 **2026-12-14 23:59 UTC**；每天最多 5 次提交，最终选 2 个 | `ENVIRONMENT_SETUP.md`（分支 2jvba6） | 是否提交由你决定 |

数据切分：
- 0.495 的公开分来自隐藏测试集，没有本地可复现的同口径分数。
- 其他会话的离线实验都按 `inchikey14` 划分查询分子与参考库，查询与参考互斥。
- 这些离线指标多次没有预测出榜单变化：retrained FPNet 7 次换模型全部下降；RR8 在本地 +0.013，在榜单上 −0.009。所以离线证据只能作为“方向不坏”的依据。

## 2. 误差分析：0.495 管线里可以改、且有依据的地方

### 2.1 cell 27 的 extlib rank-1 overlay（本轮重点）

overlay 对不受谱库保护（`library_max < 0.90`）的分子，用外部谱库（GNPS 重建版加 MassBank）做匹配，把最佳匹配直接放到第 1 名。用手工样例确认了两个缺陷（`tests/test_frp5_overlay.py`）：

1. **只比较前体 m/z 和极性，不比较加合物或中性质量。**
   - 例：一个 [M+Na]+ 查询（咖啡因，中性质量 194.08）的前体 m/z 落在某个 [M+H]+ 参考谱的窗口内，于是一个质量为 180.06 的结构被放到第 1 名。
   - 这个结构不可能是答案；如果原第 1 名正确，MRR 会从 1 降到 0.5。
2. **用 SMILES 字符串判断“已在列表中”。**
   - 同一结构换一种写法（例如 `Cn1c(=O)c2c(ncn2C)n(C)c1=O` 与 `CN1C=NC2=C1C(=O)N(C(=O)N2C)C`）会被当作新候选插到第 1 名，旧条目仍留在列表中。
   - 在比赛重跑中，cell 38 断言“评分口径下无重复”，这种情况会让 **notebook 直接失败，整次提交没有分数**。
   - 0.495 那次重跑通过了 cell 38，说明在当时那份代码和隐藏集上没有触发；但任何会增加提升次数的改动（例如换度量）都可能触发。

度量与阈值的已有真实证据：me8ldr 分支用 train.parquet 做过离线校准。
- 查询：2,225 个 known 分子和 2,250 个 novel 分子的 timsTOF 谱。
- 参考库：train 内的非 timsTOF 谱。

`kaggle_frp5/overlay_decision.py` 的支配关系分析（`reports/frp5_overlay/real_offline_me8ldr/DECISION.md`）：

| 设置 | known 正确提升 | known 错误提升 | novel 误提升 |
|---|---:|---:|---:|
| 当前：sqrt-cosine 0.015 Da，TAU 0.80 | 0.868 | 0.012 | 0.046 |
| 加权熵 0.01 Da，TAU 0.65 | 0.937 | 0.006 | 0.040 |
| **加权熵 0.01 Da，TAU 0.70** | **0.909** | **0.005** | **0.029** |

- overlay 只改第 1 名：正确提升使倒数名次变为 1，错误提升使真值下移一位。所以三项比率都不差的设置，在任何 known/novel 比例下期望都不会更差，前提是这些比率能迁移到隐藏集。
- 选 0.70 而不是 0.65：隐藏集主要是库外新分子，0.70 的 novel 误提升最低。
- 局限：
  - 这次校准用 train 内的谱代替实际挂载的 GNPS/MassBank 库，并且要求加合物相同；
  - 没有计入 LIB_TAU 保护，也没有区分原第 1 名本来就正确的情况。
  - 因此提供 `kaggle_frp5/calibration/` 在真实挂载库上复核。

### 2.2 其余后处理层（静态审查，`reports/frp5_overlay/layer_review/`）

| 编号 | 发现 | 证据 | 处理 |
|---|---|---|---|
| F1 | cell 38 在比赛重跑中断言网络层、FR、P5 都已 `applied`。cell 26 的 1800 s 预算或 2 GB 内存保护、cell 37 的会话守卫任一触发，都会让整次运行失败，而不是退回较早层的结果 | cell 38 第 40–49 行，已核对 | **resilient 变体**：只把这些断言改为记录警告 |
| F2 | cell 22 第 3 步回填可能写回评分口径下重复的条目，空 key 的条目也会被保留 | `repro.py` 的 R2 | 0.495 在隐藏集上未触发。上游不改则无影响，本轮不改，记入后续 |
| F3 | cell 21 的质量先验表缺少 `[M-H2O+H]+` 等加合物，这些分子没有质量惩罚和 rank-1 质量规则（结果为 NaN，不会静默给 0） | R1 | 会移动第 1 名，需要榜单证据，本轮不改 |
| F4 | cell 22 的 LOTUS 索引只取第一张谱的中性质量，遇到 NaN 就跳过该分子 | R6 | 影响小，记入后续 |
| F5 | 网络层的 z 分数会把极弱证据放大（第 25 名可以升到第 6 名）；网络层只用 [M+H]+/[M-H]- 谱 | R3 | 只记录，属于已上榜的设计 |

### 2.3 放弃或沿用他人结论的方向

| 方向 | 结论 | 理由 |
|---|---|---|
| 最终列表按评分口径去重 / 删除非法 SMILES 的新层 | 放弃 | cell 38 已断言二者成立，新增一层没有作用 |
| analog 证据后置层（λ 0.35） | 不进主线 | 榜单 0.495 → 0.495，无可测收益（me8ldr） |
| 重训 RR8 + `V8='BOTH'` | 放弃 | 榜单 0.486，比 0.495 低（1l87sf） |
| 31 个损失特征的扩展词典 | 放弃 | 在 RR8 特征上 −0.004，CI 跨 0（1l87sf） |
| 更换神经打分器或重训 FPNet | 放弃 | 历史上 7 次换模型榜单全部下降（cell 2 表） |

## 3. 实验结果

### 3.1 真实数据

**本轮没有在真实数据上运行任何实验**：容器中没有比赛数据，Kaggle API 返回 401。可引用的真实证据只有第 1 节、第 2.1 节表中由其他会话产出的数字，原始 JSON 已复制到 `reports/frp5_overlay/real_offline_me8ldr/`。

### 3.2 合成或手工小样本（只验证行为，不是比赛分数）

| 检查 | 结果 |
|---|---|
| `overlay_v2` 的 `baseline` 预设与原 cell 27 在同一输入树上 | `submission.csv` 逐字节一致，审计 JSON 一致（耗时字段除外） |
| guarded：[M+Na]+ 查询配到质量不符的参考 | 原版把葡萄糖放到第 1 名；guarded 不提升 |
| guarded：同一结构换写法 | 原版留下重复项（会触发 cell 38 断言）；guarded 去掉旧条目，记录旧名次为 3 |
| 熵相似度手算 | 完全相同 = 1；一个峰对一半 = 0.5；0.01 Da 在容差内、0.0101 Da 不在 |
| 校准脚本（手工 train/extlib 树） | 原版 cosine 在“去掉真值”情形下误提升率为 1.0；加守卫后为 0.0 |
| resilient cell 38 | 网络层报告 timeout、输入哈希不符时不抛错，记入 `soft_check_failures`；评分口径重复和非法 SMILES 仍然抛错；不改动 `submission.csv` |
| 变体 notebook | 只改动预期的 cell（27 和/或 38）；不含提交或凭据字符串 |
| 合成压力测试（20 万参考谱、1,600 张查询谱、8.5 万个候选对） | cosine 4.2 s；加权熵 7.6 s；峰值 RSS 约 540 MB。对 cell 37 的会话守卫影响可以忽略 |
| 全部测试 | 见第 5 节 |

## 4. 复现命令

```bash
.venv/bin/python kaggle_frp5/extract_baseline.py
```

```bash
.venv/bin/python kaggle_frp5/build_variants.py
```

```bash
.venv/bin/python kaggle_frp5/overlay_decision.py
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m unittest discover -s tests
```

在 Kaggle 上手动运行的校准步骤见 `kaggle_frp5/README.md`。

## 5. 测试

- 命令同上。结果：**83 项全部通过，1 项跳过**。
  - 跳过的是 `test_real_manifest_no_leakage`，原因 `No prepared data`。
  - 新增测试：`tests/test_frp5_overlay.py` 10 项、`tests/test_frp5_variants.py` 5 项。

## 6. 阻塞与下一步

阻塞：
- 容器里没有 `KAGGLE_API_TOKEN`，所以拿不到比赛数据、挂载数据集、checkpoint 和提交记录。
- FRP5 需要 11 个 Kaggle 数据集和 T4 GPU，无法在本地运行。

下一步（都需要你手动操作）：
1. 在 Kaggle CPU 上运行 `kaggle_frp5/calibration/` 的 notebook，确认加权熵 TAU 0.70 和质量守卫在真实挂载库上同样占优。
2. 如果你决定在今天截止前（2026-12-14 23:59 UTC）使用剩余提交次数，按风险从低到高：
   - `resilient`：所有层都成功时输出不变；
   - `guarded_resilient`：只去掉不可能正确的提升；
   - `entropy070_resilient`：提升行为变化最大，需要校准支持。
   公开榜只覆盖约 125 个分子，结果在 ±0.004 内应视为噪声。最终选哪 2 个提交，不应只看公开榜。
3. 如果之后还要继续改进：处理 F2–F4 的潜在路径；把 analog kernel 换成 hybrid entropy 并重算 ranker 特征（me8ldr 报告中的第 2 项，需要真实数据和 GPU）。
