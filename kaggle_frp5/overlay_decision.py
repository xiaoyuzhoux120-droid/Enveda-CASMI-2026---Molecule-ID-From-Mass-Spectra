"""Which overlay settings are no worse than the current one on every measured rate (real-data calibration).

Input: research/spectral_matching/results/overlay_calibration.json from branch claude/project-thread-me8ldr
(train.parquet timsTOF queries vs non-timsTOF train spectra as a stand-in library, same adduct, >= 4 peaks;
copied to reports/frp5_overlay/real_offline_me8ldr/). The overlay changes rank 1 only, so for one molecule:
  correct promotion  -> reciprocal rank becomes 1 (gain >= 0),
  wrong promotion    -> the truth moves down one place (loss >= 0),
so a setting with a higher correct rate and lower wrong / novel-false rates cannot lose in expectation,
whatever the mix of known and novel molecules, provided the rates transfer to the hidden test.

    python kaggle_frp5/overlay_decision.py [calibration.json] > reports/frp5_overlay/real_offline_me8ldr/DECISION.md
"""
import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / 'reports/frp5_overlay/real_offline_me8ldr/overlay_calibration.json'
CURRENT = ('overlay_cos_sqrt_0.015 (current)', '0.8')


def rows(data):
    for name, d in data.items():
        for tau, r in d['curve'].items():
            yield name, tau, r


def dominating(data, current=CURRENT):
    cur = data[current[0]]['curve'][current[1]]
    out = []
    for name, tau, r in rows(data):
        if (name, tau) == current:
            continue
        if (r['known_correct'] >= cur['known_correct'] and r['known_wrong'] <= cur['known_wrong']
                and r['novel_false'] <= cur['novel_false']):
            out.append(dict(setting=name, tau=float(tau), **{k: round(v, 4) for k, v in r.items()},
                            d_correct=round(r['known_correct'] - cur['known_correct'], 4),
                            d_wrong=round(r['known_wrong'] - cur['known_wrong'], 4),
                            d_novel_false=round(r['novel_false'] - cur['novel_false'], 4)))
    return cur, sorted(out, key=lambda x: -x['d_correct'])


def markdown(path=DEFAULT):
    data = json.loads(Path(path).read_text())
    cur, dom = dominating(data)
    n = {k: (v['n_known'], v['n_novel']) for k, v in data.items()}
    lines = ['# Overlay 设置的支配关系（真实数据离线校准，来源 me8ldr 分支）', '',
             f'当前设置 sqrt-cosine 0.015 Da、TAU 0.80：known 正确 {cur["known_correct"]:.4f}，'
             f'known 错误 {cur["known_wrong"]:.4f}，novel 误提升 {cur["novel_false"]:.4f}。'
             f'样本（known, novel）：{n[CURRENT[0]]}。', '',
             '下表列出三项比率都不差于当前设置的组合，按正确率增量排序：', '',
             '| 设置 | TAU | known 正确 | known 错误 | novel 误提升 | Δ正确 | Δ错误 | Δ误提升 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in dom:
        lines.append(f"| {r['setting']} | {r['tau']:.2f} | {r['known_correct']:.4f} | {r['known_wrong']:.4f} | "
                     f"{r['novel_false']:.4f} | {r['d_correct']:+.4f} | {r['d_wrong']:+.4f} | {r['d_novel_false']:+.4f} |")
    lines += ['', '局限：参考库是 train 内非 timsTOF 谱（不是 FRP5 实际挂载的 GNPS extlib/MassBank），'
              '且要求加合物相同（线上 overlay 不检查加合物）；未计入 LIB_TAU 保护和管线原有 rank 1 是否已正确。'
              '因此这只是“不会更差”的必要证据，不是榜单估计。用 kaggle_frp5/overlay_calibration.py '
              '在真实挂载库上复核。']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    print(markdown(sys.argv[1] if len(sys.argv) > 1 else DEFAULT), end='')
