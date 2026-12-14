# 管线映射与审计（2026-12-14）

本文件回答三个问题：数据、模型、特征、验证、推理分别对应哪段代码；验证中是否存在泄漏；指标实现是否正确。
本次会话**没有真实比赛数据**（无 `data/`、无 Kaggle 凭据），所以下面的结论分两类：**读代码确认**的，以及**在合成数据上复现**的。合成数据上的数值只说明“机制存在”，不代表真实数据上的影响大小。

## 1. 对应关系

| 层 | 历史检索线（`baseline.py`→`consensus.py`→`improved.py`→`hybrid.py`） | 神经线（`casmi_ml/`） | 新统一入口（`casmi_exp/`） |
|---|---|---|---|
| 数据 | `train.parquet` 全量流式扫描；按测试中性质量 ±35 ppm 预筛（`baseline.load_candidates` / `improved.scan_library`）；丢弃 \|precursor_error_ppm\|>30 的参考谱 | `casmi_ml.data.prepare`：按 `SHA256("42:"+inchikey14)` 分 train/dev/holdout（80/10/10），`enveda-np-examples` 分子单列 diagnostic；每分子蓄水池抽样 ≤4 条谱 | `casmi_exp.data.build`：同一哈希切分；查询帧只含测试形状的列；库写成独立 parquet；去除查询谱、（unknown）同分子全部谱、（可选）整源、字节级相同副本 |
| 特征 | 0.1 Da 分箱、√强度×√(m/z/100)、≤100 峰、余弦（`baseline.vectorize`）；`improved` 另加精确峰/中性丢失匹配 | 1 Da 直方图、中性丢失直方图、元数据、64 峰 token（`casmi_ml.data.features`）；Morgan r2/2048 指纹目标 | `methods.Retrieval`：上面检索特征全部参数化（ppm、分箱、峰数、强度/质量幂、共识权重、加合物表、平局规则、预筛下限） |
| 模型 | 无训练；共识 0.65·max+0.35·top3 均值；COCONUT 类似物按指纹 Tanimoto×参考分数×质量高斯；`blend` 保护库首位后交替 | MLP / enhanced / metadata / DeepSets / Transformer（`models.py`）；60K 残差 MLP（`scale_models.py`）；直接排序编码器（`direct_models.py`）；逻辑回归路由（`router_*`） | 直接调用历史函数（`legacy_baseline/consensus/improved/hybrid`）+ 参数化 `retrieval` |
| 验证 | `improved.py --validation`：NP 源查询，库排除该源，按 inchikey14 奇偶分两半；`coconut_experiment.py`：屏蔽 inchikey14 模拟类 2 | dev 选择、holdout 冻结后一次验收、新抽 2,000 分子二次验收、bootstrap；`known_audit` 做 NP 已知谱门槛 | known / unknown / labelled_test 三种协议；dev 选择、holdout 确认；bootstrap 与配对差 CI；误差分组 |
| 推理 | 各脚本 `main`：test.parquet→CSV；Kaggle notebook 内嵌同源代码 | `inference.py` / `secondary_inference.py` / `*_release.py`：冻结配方 + 离线包 | 不生成提交；只对带标签的**合成**测试集打分 |

## 2. 审计发现

| # | 发现 | 证据 | 状态 |
|---|---|---|---|
| F1 | **已知谱验证存在副本泄漏路径。** `improved.py --validation` 与 `casmi_ml.known_audit` 只排除 NP 源，不排除其它源中与查询**字节相同**的谱副本；查询可匹配到自己的副本。（`casmi_ml.ranking.Evaluation` 的 dev/holdout known 条件已按同键签名去副本，不受影响。） | 读代码确认。合成数据（刻意设置较高副本率）：0.9242 → 0.5956，配对差 +0.329，CI95 [0.290, 0.368] | `improved.py` 新增 `--exclude-copies`（默认关闭，以便复现历史数值）；`casmi_exp` 默认去副本；新增 `audit-copies` 以测量真实数据副本数。**真实数据上的影响大小未验证** |
| F2 | **平局顺序依赖不稳定排序。** `baseline.predict`、`improved.rank_group`、`hybrid.coconut_rank` 只按分数排序，平局次序取决于 `np.argsort(masses)` 的默认（不稳定）排序；不同 NumPy 版本或 CPU SIMD 实现可能给出不同的相等质量顺序。这与 NEXT_STEPS P0 记录的“194 对类似物反转均为精确同分”吻合，可能是其根因 | 本机演示：10,000 个含重复的质量中 7,987 个位置在 quicksort 与 stable 之间不同。新测试：确定性模式下打乱库/COCONUT 行序，三种历史方法输出完全不变 | 三个脚本新增 `deterministic=False` 参数（稳定排序 + inchikey14 平局规则 + improved 的内容级平局规则）。默认关闭，保持历史输出。合成：完整列表变化 21/504、27/400，首位变化 0、1，MRR 差 CI 跨 0。**未在 Kaggle 环境核对** |
| F3 | **0.006 Da 下限在低质量时失效。** `load_candidates` / `scan_library` 预筛只用 35 ppm，`predict` 再用 max(35 ppm, 0.006 Da)；低于约 171 Da 时，35–0.006 Da 之间的候选在预筛时已被丢弃 | 读代码 + `retrieval` 用 `prefilter_floor=false` 与 `legacy_consensus` 504/504 名次完全一致，打开下限后出现差异 | 小问题；历史脚本不改，`retrieval` 用参数记录。合成 dev 差 +0.0010（无 CI 结论） |
| F4 | **未知加合物写法导致中心质量缺失。** `ADDUCT_MASS` 只有 10 种写法；若一个分子的所有谱都是未收录写法，`baseline/consensus` 以 0 为中心质量、取质量最低的 150 条记录，结果无意义；部分未收录时这些谱不参与中心质量 | 读代码；合成数据中 `adduct_support=none` 的分子 MRR 为 0 | 新增通用加合物解析 `methods.parse_adduct`（对 10 种已有写法与旧表误差 <1e-5）。合成消融：dev +0.0101 CI [0.0031, 0.0192]，holdout 确认 +0.0175 CI [0.0079, 0.0286]。合成数据刻意含 ~7% 未收录写法，**真实词表占比未验证** |
| F5 | **指标实现。** `casmi_ml.ranking.metrics` 与新 `casmi_exp.metrics` 一致（有测试）。新实现另把重复结构和无效 SMILES 计入占位、对 >25 的列表标记 `over_k`。本地以 inchikey14 比对；Kaggle 实际匹配规则（InChIKey 首段或其他）**未核实** | 测试 `test_matches_casmi_ml_metric`、`test_rank_duplicates_and_missing` | 新增 `audit-keys`：检查给定 inchikey14 与 RDKit 从 `normalized_smiles` 算出的首段是否一致（真实数据未运行） |
| F6 | **切分泄漏。** `casmi_ml` 按 inchikey14 哈希做分子不相交切分，预处理只在训练样本上拟合，参考谱只来自训练分子；COCONUT 可能含留出结构，这是有意模拟测试场景，不是标签泄漏。`improved.py` 的奇偶两半都在选择模式时被看过，第二半不是真正的留出集 | 读代码 | 未发现标签泄漏；`improved.py` 两半的数值宜视为开发结果 |
| F7 | **验证与测试分布差异。** 历史 dev 已知谱模拟每分子固定 4 条查询谱，可见测试为 1–9 条（均值 3.03）；类别比例未知；可见测试多为高相似度已知谱 | 历史文档 NEXT_STEPS | `casmi_exp` 的 known 协议按每分子自然谱数的一半作为查询，误差分组按谱数分层报告 |
| F8 | **兼容性。** 新环境为 pandas 3.1 / NumPy 2.5 / RDKit 2026.09；现有 30 项测试全部通过。pandas 3 的 `groupby.apply` 不再传分组列，新代码已避开 | 测试输出 | — |

## 3. 未验证项（需要真实数据或 Kaggle）

- F1、F4 在真实 `train.parquet` 上的规模：运行 `audit-copies`、统计未收录加合物占比。
- F2 是否真能解释 Kaggle 与本地差异：需在 Kaggle 运行确定性模式，与本地逐行比较。
- Kaggle 打分是否用 InChIKey 首段匹配。
- 所有合成实验结论能否迁移到真实谱（合成谱由断键模拟，远比真实谱规则）。
