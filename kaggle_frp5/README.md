# kaggle_frp5：0.495 最佳方案（FRP5）的可回退基线与增量变体

本目录不运行 Kaggle，也不提交预测。所有 notebook 都只供你在 Kaggle 上**手动**上传和运行。

| 路径 | 内容 |
|---|---|
| `baseline/casmi26-nightly-frp5-20261119.ipynb` | FRP5 基线（公开榜 0.495，提交 58552147）。由 `extract_baseline.py` 从分支 `claude/project-thread-me8ldr` 的 analog notebook 去掉末尾 2 个 cell 得到 |
| `baseline/cells_manifest.json` | 每个 cell 的 sha256；来源分支的 commit 和文件 sha256 |
| `overlay_v2.py` | cell 27（extlib rank-1 overlay）的替换实现。`baseline` 预设与原 cell **逐字节一致**（测试保证） |
| `build_variants.py` | 生成 `variants/<名称>/` 下的变体 notebook，并写出 `variants/manifest.json`（记录每个变体改动了哪些 cell） |
| `overlay_calibration.py`、`calibration/` | 在真实挂载库上校准 overlay 的只读脚本，以及可手动运行的 Kaggle notebook |
| `cell_patches.py` | cell 21/22 的可选补丁（F2/F3/F4），开关缺省时与原 cell 行为一致（测试在真实 cell 源码上对比输出字节） |
| `adduct_mass_calibration.py` | 在 train 上按加合物统计“标签推出的中性质量 − 分子式质量”的 ppm：守卫的代价上界、cell 21 质量带是否适合失水加合物。已并入 `calibration/` notebook 第 4 个 cell。**未实测** |
| `overlay_decision.py` | 基于已有真实数据离线校准（me8ldr 分支）的支配关系分析 |

## 变体

| 变体 | 改动的 cell | 内容 | 依据 |
|---|---|---|---|
| `guarded` | 27 | 保留原 cosine/TAU 0.80，另加两条规则：质量一致性守卫；按评分口径去重 | 有条件结论（第四轮修正）：只有在查询加合物标签错误、前体误差超出 20 ppm + 0.005 Da、或评分把中性最大片段质量不同的结构算作同一答案时，守卫才会拦下本应正确的提升；去重只在原版会留下重复（cell 38 会让整次运行失败）时与原版不同。不可解析的参考谱不再被提升 |
| `entropy070` | 27 | 改用加权熵、0.01 Da、TAU 0.70，加上同样两条规则 | 真实数据离线校准中三项比率都优于当前设置 |
| `resilient` | 38 | 层状态断言改为记录警告；格式和评分口径去重的断言保留 | 所有层都成功时输出逐字节一致；有层失败时仍有分数，而不是整次运行失败 |
| `guarded_resilient` | 27, 38 | 组合 | |
| `entropy070_resilient` | 27, 38 | 组合 | |
| `cell22fix_resilient` | 22, 38 | 层审查 F2（去掉不可解析和评分口径重复的条目，不补位）+ F4（LOTUS 用第一个有限中性质量）+ 韧性检查；F3 不启用 | 无此类条目时 cell 22 输出逐字节一致；在 cell 22 输出处不降低 MRR，下游 FR/网络层会在列表内重排，全流程只是有条件结论 |

“按评分口径去重”指：去掉立体信息、经 RDKit 互变异构体规范化后，取 InChIKey 第一段作为结构身份；同一身份在列表中只保留一个。这与 cell 38 断言唯一的口径相同。

## 重新生成

```bash
.venv/bin/python kaggle_frp5/extract_baseline.py
```

```bash
.venv/bin/python kaggle_frp5/build_variants.py
```

```bash
.venv/bin/python -m unittest tests.test_frp5_overlay tests.test_frp5_variants tests.test_frp5_cell_patches
```

## 手动运行建议（由你决定是否执行）

1. 先运行 `calibration/` 下的 notebook。
   - 环境：CPU，关闭互联网。
   - 挂载：比赛数据、`taeyangg4/casmi26-extlib-gnps-full`、`samartalwar/casmi-2026-spectral-library-massbankharmonized`。
   - 输出 `summary.json` 中的 `configs_no_worse_on_all_four_rates` 列出在真实挂载库上四项比率都不差于当前设置的配置。
   - 守卫误拦率：`as_is` 情形下 `cosine` 与 `cosine_guard` 的正确提升率之差。
   - `adduct_mass/adduct_mass_table.csv`：`outside_guard` 是守卫可能误拦的谱比例上界；失水加合物的 `outside_free` 若明显高于 [M+H]+，就不要启用 F3。
2. 如果要提交，在 Kaggle 上复制原 FRP5 notebook（所有挂载保持不变），用变体 notebook 的内容替换。
   - 运行环境与原版相同：GPU T4，关闭互联网。
   - 公开榜约 125 个分子，单个分子从第 2 名升到第 1 名约 +0.004。差距在 0.001–0.004 以内应视为噪声。
