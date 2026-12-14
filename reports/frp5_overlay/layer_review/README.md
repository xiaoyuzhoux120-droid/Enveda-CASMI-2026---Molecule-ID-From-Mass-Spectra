# FRP5 层审查（静态代码审查 + 手工复现）

- `LAYER_REVIEW.md`：对 0.495 FRP5 notebook 后处理层（cell 21/22、24、26、35、37、38、40）的审查。cell 27 另见 `kaggle_frp5/overlay_v2.py`。
- `repro.py`：报告中 R1–R7 的最小复现。运行方法：

```bash
python kaggle_frp5/extract_baseline.py --cells /tmp/frp5_cells
cp reports/frp5_overlay/layer_review/repro.py /tmp/frp5_cells/
git show origin/claude/project-thread-me8ldr:research/spectral_matching/analog_layer.py > /tmp/frp5_cells/analog_layer.py
(cd /tmp/frp5_cells && CASMI_REPO=$OLDPWD python repro.py)
```

这些复现只用手写的小样本，不含比赛数据。报告中的行号对应抽取出的 cellNN.py。
