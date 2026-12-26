"""Generate 5 publication-grade 300-DPI figures for Phase 3 report, slides, and portfolio."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ARTIFACTS=Path(__file__).resolve().parent/'artifacts'
FIGURES_DIR=ARTIFACTS/'figures'
PHASE2=ARTIFACTS
def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))
assert load_json(ARTIFACTS/"phase3_results.json")["lock"]["selected"]==load_json(ARTIFACTS/"dev_ablation.json")["selected"]


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#183549"
TEAL = "#146778"
TEAL_LIGHT = "#4E9AAA"
RUST = "#B04A36"
GOLD = "#C88A2E"
SLATE = "#647B86"
PALE = "#EDF5F5"
GRID = "#DCE6E9"


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9BAFB8")
    ax.spines["bottom"].set_color("#9BAFB8")
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def fig1_architecture(out_path: Path):
    fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.35, 5.02, "Phase 1 → Phase 2 → Phase 3 科研演进与三期双头频时泛化架构", fontsize=15, fontweight="bold", color=INK)
    ax.text(0.35, 4.70, "从周期分类到 250ms 事件定位，再到跨设备域泛化（PCEN + 物理频响增强 + 双头 FT-CRNN + 四次幂积分 DP）", fontsize=9.8, color=SLATE)

    # Top timeline row
    stages = [
        (0.35, 3.65, 3.55, 0.82, "#EBF3F5", TEAL, "Phase 1 · 周期分类与《五脏相音》", "ICBHI 周期级 SVM / CNN / 融合\n八度折叠五音频带量化 + Streamlit 原型"),
        (4.25, 3.65, 3.55, 0.82, "#F9EEEB", RUST, "Phase 2 · 事件定位与预算回听", "250ms GBDT + p⁴ DP · 开发集五次重分组\n历史设备 Litt3200 −42.2 pp & 99.1% 误通过"),
        (8.15, 3.65, 3.70, 0.82, "#E7F4F1", "#0E5A5E", "Phase 3 · 跨设备泛化 + 外部零泄露验证", "ICBHI DEV LODO 选型冻结\nSPRSound 儿科独立中心跨设备盲测"),
    ]
    for x, y, w, h, bg, bd, title, body in stages:
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.09", fc=bg, ec=bd, lw=1.6)
        ax.add_patch(box)
        ax.text(x + 0.14, y + h - 0.26, title, fontsize=9.6, fontweight="bold", color=bd)
        ax.text(x + 0.14, y + 0.16, body, fontsize=8.0, color=INK, va="bottom")
    for x0, x1 in [(3.98, 4.18), (7.88, 8.08)]:
        ax.annotate("", xy=(x1, 4.06), xytext=(x0, 4.06), arrowprops=dict(arrowstyle="->", color=INK, lw=1.8))

    # Architecture flow (middle + bottom)
    nodes = [
        (0.35, 1.45, 1.75, 1.65, PALE, TEAL, "1. 抗静音前端", "80–1800 Hz 带通\n活动区 RMS 归一\n(免疫首尾补零)\nPCEN-Mel 40 维\n+ Δt / Δf 三通道"),
        (2.45, 1.45, 1.80, 1.65, "#F7F3EA", GOLD, "2. 物理域增强", "仅训练侧启用：\n• 低通 1.1–1.8kHz\n  (近似带宽变化)\n• ±6 dB 频响倾斜\n• 轻度带内噪声\n• SpecAugment"),
        (4.60, 1.45, 2.55, 1.65, "#EBF3F5", TEAL, "3. 双分支建模（DEV 冻结）", "M1: PCEN 相对特征 LightGBM\n   (无绝对频带能量 + 温和权重)\nM2: FT-CRNN (78,185 参数)\n   2D-Conv + 频时 SE 注意力\n   + 2 层 BiGRU → 0.25s 序列"),
        (7.50, 2.28, 2.00, 0.90, "#E7F4F1", "#0E5A5E", "头 A · 事件定位", "Crackle / Wheeze\nFocal BCE + 录音内\nPairwise Ranking"),
        (7.50, 1.15, 2.00, 0.90, "#F9EEEB", RUST, "头 B · 校准拒识", "Masked Attention Pool\n原始正负比 BCE\n解决误通过率失控"),
        (9.85, 1.45, 2.00, 1.65, PALE, INK, "4. 概率 DP 回听", "锁定解码器 p4\n四次幂加权积分\n精确非重叠 DP\n(4s / 8s / 12s 预算)\n→ 交互回听 + A/B 盲听"),
    ]
    for x, y, w, h, bg, bd, title, body in nodes:
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.09", fc=bg, ec=bd, lw=1.4)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.22, title, fontsize=9.1, fontweight="bold", color=bd, ha="center", va="center")
        ax.text(x + 0.12, y + h - 0.44, body, fontsize=7.6, color=INK, va="top", linespacing=1.42)

    arrows = [
        ((2.16, 2.28), (2.39, 2.28)),
        ((4.31, 2.28), (4.54, 2.28)),
        ((7.21, 2.55), (7.44, 2.72)),
        ((7.21, 2.00), (7.44, 1.62)),
        ((9.56, 2.72), (9.79, 2.45)),
        ((9.56, 1.62), (9.79, 2.08)),
    ]
    for p0, p1 in arrows:
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))

    # Bottom governance bar
    gov = mpatches.FancyBboxPatch((0.35, 0.25), 11.50, 0.56, boxstyle="round,pad=0.04,rounding_size=0.07", fc="#F4F6F7", ec="#B7C5CC", lw=1.0)
    ax.add_patch(gov)
    ax.text(
        6.10,
        0.53,
        "ICBHI 开发集选型（77 人，526 条）并冻结。"
        "SPRSound (201 人, 724 条) 作零泄露外部验证，ICBHI 官方测试仅作历史对照。",
        fontsize=8.3,
        color=INK,
        ha="center",
        va="center",
        fontweight="bold",
    )

    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def fig2_lodo_ablation(ablation: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Best per model family on DEV LODO-CV (4s Hit@1 delta vs center window)
    p2_s = ablation["phase2_ref_lodo"]["summary"]["4"]["hit1"]["delta"]
    grid = ablation["ablation_grid"]
    def best_of(prefix):
        cands = [e for e in grid if e["model"].startswith(prefix)]
        return max(cands, key=lambda e: e["score"])

    sel = ablation["selected"]
    items = [
        ("Phase 2\n(冻结基线)", p2_s[0] * 100, p2_s[1] * 100, p2_s[2] * 100, RUST),
        (f"M1 PCEN-GBDT\n({best_of('M1_')['decoder']})", best_of("M1_")["lodo_4s_hit1_delta"], *best_of("M1_")["lodo_4s_hit1_delta_ci"][1:], SLATE),
        (f"M2 FT-CRNN\n({best_of('M2_')['decoder']})", best_of("M2_")["lodo_4s_hit1_delta"], *best_of("M2_")["lodo_4s_hit1_delta_ci"][1:], TEAL_LIGHT),
        (f"三期选中方案\n{sel['model']} ({sel['decoder']})", ablation["selected_lodo_summary"]["4"]["hit1"]["delta"][0] * 100, ablation["selected_lodo_summary"]["4"]["hit1"]["delta"][1] * 100, ablation["selected_lodo_summary"]["4"]["hit1"]["delta"][2] * 100, TEAL),
    ]
    xs = np.arange(len(items))
    vals = [x[1] for x in items]
    errs_low = [x[1] - x[2] for x in items]
    errs_hi = [x[3] - x[1] for x in items]
    colors = [x[4] for x in items]

    bars = ax1.bar(xs, vals, width=0.58, color=colors, edgecolor="none", zorder=3)
    ax1.errorbar(xs, vals, yerr=[errs_low, errs_hi], fmt="none", ecolor=INK, capsize=4, lw=1.4, zorder=4)
    ax1.axhline(0, color=INK, lw=1.0, linestyle="--", alpha=0.7)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([x[0] for x in items], fontsize=8.8)
    ax1.set_ylabel("4 秒 Hit@1 差值（模型 − 中间窗，百分点）", fontsize=9.5, color=INK)
    ax1.set_title("A. ICBHI 开发集留一设备交叉验证 (LODO-CV)", fontsize=11, fontweight="bold", color=INK, pad=10)
    for x, v, hi in zip(xs, vals, [it[3] for it in items]):
        ax1.text(x, max(v, hi) + 1.0, f"{v:+.2f} pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
    ax1.set_ylim(min(min(x[2] for x in items) - 4, -8), max(x[3] for x in items) + 7)
    _clean_ax(ax1)

    # Panel B: Decoder ablation for the selected model family
    dec_order = ["p4", "p2", "p1", "union_prob"]
    dec_labels = ["p⁴\n(二期基线)", "p²\n(中度聚焦)", "p¹\n(线性均值)", "−log(1−p)\n(联合概率)"]
    sel_name = sel["model"]
    dec_vals, dec_lo, dec_hi = [], [], []
    for dec in dec_order:
        hit = next(e for e in grid if e["model"] == sel_name and e["decoder"] == dec)
        dec_vals.append(hit["lodo_4s_hit1_delta"])
        dec_lo.append(hit["lodo_4s_hit1_delta"] - hit["lodo_4s_hit1_delta_ci"][1])
        dec_hi.append(hit["lodo_4s_hit1_delta_ci"][2] - hit["lodo_4s_hit1_delta"])
    dx = np.arange(len(dec_order))
    dcols = [TEAL if d == sel["decoder"] else "#96B5BC" for d in dec_order]
    ax2.bar(dx, dec_vals, width=0.56, color=dcols, zorder=3)
    ax2.errorbar(dx, dec_vals, yerr=[dec_lo, dec_hi], fmt="none", ecolor=INK, capsize=4, lw=1.4, zorder=4)
    ax2.axhline(0, color=INK, lw=1.0, linestyle="--", alpha=0.7)
    ax2.set_xticks(dx)
    ax2.set_xticklabels(dec_labels, fontsize=8.6)
    ax2.set_ylabel("4 秒 Hit@1 差值（百分点）", fontsize=9.5, color=INK)
    ax2.set_title(f"B. 解码器消融 ({sel_name}, LODO-CV)", fontsize=11, fontweight="bold", color=INK, pad=10)
    for x, v, ehi in zip(dx, dec_vals, dec_hi):
        ax2.text(x, v + ehi + 0.9, f"{v:+.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
    ax2.set_ylim(min(v - el for v, el in zip(dec_vals, dec_lo)) - 4, max(v + eh for v, eh in zip(dec_vals, dec_hi)) + 6)
    _clean_ax(ax2)

    fig.suptitle("ICBHI 开发集 LODO-CV 选型与消融分析（零触碰官方测试与外部数据集）", fontsize=12.5, fontweight="bold", color=INK, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def fig3_external_sprsound(res: dict, out_path: Path):
    spr = res["sprsound_external"]["icbhi_mapped"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.2, 1.05]})
    fig.patch.set_facecolor("white")

    # Panel A: 4s Hit@1 baselines vs Phase 3
    labels = ["均匀随机\n期望", "最响 4s\n能量窗", "连续中间窗\n(Center)", "Phase 3\n冻结模型"]
    means = [
        spr["4"]["random_hit1"][0] * 100,
        spr["4"]["loudest_hit1"][0] * 100,
        spr["4"]["hit1"]["center"][0] * 100,
        spr["4"]["hit1"]["model"][0] * 100,
    ]
    lo = [
        spr["4"]["random_hit1"][1] * 100,
        spr["4"]["loudest_hit1"][1] * 100,
        spr["4"]["hit1"]["center"][1] * 100,
        spr["4"]["hit1"]["model"][1] * 100,
    ]
    hi = [
        spr["4"]["random_hit1"][2] * 100,
        spr["4"]["loudest_hit1"][2] * 100,
        spr["4"]["hit1"]["center"][2] * 100,
        spr["4"]["hit1"]["model"][2] * 100,
    ]
    xs = np.arange(len(labels))
    cols = ["#AAB8BE", GOLD, SLATE, TEAL]
    ax1.bar(xs, means, width=0.58, color=cols, zorder=3)
    ax1.errorbar(xs, means, yerr=[np.array(means) - np.array(lo), np.array(hi) - np.array(means)], fmt="none", ecolor=INK, capsize=4, lw=1.4, zorder=4)
    for x, m, h in zip(xs, means, hi):
        ax1.text(x, h + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylabel("患者等权 4 秒 Hit@1 (%)", fontsize=9.5, color=INK)
    ax1.set_ylim(0, max(hi) + 14)
    ax1.set_title("A. 4 秒首次完整命中率对比（多基线）", fontsize=11, fontweight="bold", color=INK, pad=10)
    _clean_ax(ax1)

    # Panel B: Paired Delta Forest Plot across budgets (Model - Center, pp)
    rows_fp = [
        ("4 s Hit@1", spr["4"]["hit1"]["delta"]),
        ("4 s Event Recall", spr["4"]["recall"]["delta"]),
        ("8 s Hit@any", spr["8"]["hit_any"]["delta"]),
        ("8 s Event Recall", spr["8"]["recall"]["delta"]),
        ("12 s Hit@any", spr["12"]["hit_any"]["delta"]),
        ("12 s Event Recall", spr["12"]["recall"]["delta"]),
    ]
    ys = np.arange(len(rows_fp))[::-1]
    for y, (lbl, d) in zip(ys, rows_fp):
        pt, l, h = d[0] * 100, d[1] * 100, d[2] * 100
        col = TEAL if l > 0 else (RUST if h < 0 else SLATE)
        ax2.plot([l, h], [y, y], color=col, lw=2.4, solid_capstyle="round", zorder=3)
        ax2.scatter([pt], [y], color=col, s=55, zorder=4)
        ax2.text(h + 1.0, y, f"{pt:+.1f} [{l:+.1f}, {h:+.1f}]", va="center", ha="left", fontsize=7.8, color=INK)
    ax2.axvline(0, color=INK, lw=1.1, linestyle="--", alpha=0.8)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows_fp], fontsize=8.8)
    ax2.set_xlabel("模型 − 中间窗（百分点，95% 患者配对 Bootstrap CI）", fontsize=9.0, color=INK)
    all_lo = min(r[1][1] * 100 for r in rows_fp)
    all_hi = max(r[1][2] * 100 for r in rows_fp)
    ax2.set_xlim(all_lo - 4, all_hi + 22)
    ax2.set_title("B. 跨预算配对差值森林图（Yunting II 儿科中心）", fontsize=11, fontweight="bold", color=INK, pad=10)
    _clean_ax(ax2)

    ms = spr["positive"]
    mp = spr["patients"]
    fig.suptitle(f"SPRSound 零泄露跨中心外部验证（{ms} 条阳性 / {mp} 位儿童患者，从未参与选型）", fontsize=12.5, fontweight="bold", color=INK, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def fig4_icbhi_device_e2(res: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Per-device 4s Hit@1 delta (Model - Center) Phase 2 vs Phase 3
    p2_dev = res["phase2_historical_baseline"]["per_device_official"]
    p3_dev = res["icbhi_historical_ref"]["per_device"]
    p2_over = res["phase2_historical_baseline"]["official"]["4"]["hit1"]["delta"]
    p3_over = res["icbhi_historical_ref"]["overall"]["4"]["hit1"]["delta"]

    cats = ["总体\n(33 人)", "AKGC417L\n(16 人)", "Meditron\n(9 人)", "Litt3200\n(9 人)"]
    p2_vals = [
        p2_over[0] * 100,
        p2_dev["AKGC417L"]["4"]["hit1"]["delta"][0] * 100,
        p2_dev["Meditron"]["4"]["hit1"]["delta"][0] * 100,
        p2_dev["Litt3200"]["4"]["hit1"]["delta"][0] * 100,
    ]
    p3_vals = [
        p3_over[0] * 100,
        p3_dev["AKGC417L"]["4"]["hit1"]["delta"][0] * 100,
        p3_dev["Meditron"]["4"]["hit1"]["delta"][0] * 100,
        p3_dev["Litt3200"]["4"]["hit1"]["delta"][0] * 100,
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, p2_vals, width=w, color=RUST, label="Phase 2 冻结基线", zorder=3)
    b2 = ax1.bar(x + w / 2, p3_vals, width=w, color=TEAL, label="Phase 3 冻结模型", zorder=3)
    ax1.axhline(0, color=INK, lw=1.0, linestyle="--")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 1.6 if h >= 0 else -1.6
        ax1.text(rect.get_x() + rect.get_width() / 2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=7.9, fontweight="bold", color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.0)
    ax1.set_ylabel("4 秒 Hit@1 差值（模型 − 中间窗，pp）", fontsize=9.4, color=INK)
    ax1.set_ylim(min(min(p2_vals), min(p3_vals)) - 12, max(max(p2_vals), max(p3_vals)) + 14)
    ax1.set_title("A. 分设备表现对比（历史参考集）", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax1.legend(frameon=False, fontsize=8.8, loc="lower left")
    _clean_ax(ax1)

    # Panel B: E2 extra attenuation (Model drop - Center drop, pp; lower/closer to 0 is better)
    p2_e2 = res["phase2_historical_baseline"]["e2_shift"]
    p3_e2 = res["icbhi_historical_ref"]["e2_attenuation"]
    modes = ["单侧裁剪\n(Crop 9%–25%)", "单侧补零\n(Pad 9%–25%)"]
    p2_crop_ed = p2_e2["crop"]["4"]["hit1"]["extra_drop"]
    p2_pad_ed = p2_e2["pad"]["4"]["hit1"]["extra_drop"]
    p2_drop = [p2_crop_ed[0] * 100, p2_pad_ed[0] * 100]
    p3_drop = [p3_e2["crop"]["extra_drop"][0] * 100, p3_e2["pad"]["extra_drop"][0] * 100]
    p2_e_lo = [p2_crop_ed[1] * 100, p2_pad_ed[1] * 100]
    p2_e_hi = [p2_crop_ed[2] * 100, p2_pad_ed[2] * 100]
    p3_e_lo = [p3_e2["crop"]["extra_drop"][1] * 100, p3_e2["pad"]["extra_drop"][1] * 100]
    p3_e_hi = [p3_e2["crop"]["extra_drop"][2] * 100, p3_e2["pad"]["extra_drop"][2] * 100]

    xm = np.arange(2)
    ax2.bar(xm - w / 2, p2_drop, width=w, color=RUST, label="Phase 2 额外衰减", zorder=3)
    ax2.bar(xm + w / 2, p3_drop, width=w, color=TEAL, label="Phase 3 额外衰减", zorder=3)
    ax2.errorbar(xm - w / 2, p2_drop, yerr=[np.array(p2_drop) - np.array(p2_e_lo), np.array(p2_e_hi) - np.array(p2_drop)], fmt="none", ecolor=INK, capsize=4, lw=1.2, zorder=4)
    ax2.errorbar(xm + w / 2, p3_drop, yerr=[np.array(p3_drop) - np.array(p3_e_lo), np.array(p3_e_hi) - np.array(p3_drop)], fmt="none", ecolor=INK, capsize=4, lw=1.2, zorder=4)
    ax2.axhline(0, color=INK, lw=1.0, linestyle="--")
    for xi, v, h in zip(xm - w / 2, p2_drop, p2_e_hi):
        ax2.text(xi, h + 1.2, f"{v:+.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    for xi, v, h in zip(xm + w / 2, p3_drop, p3_e_hi):
        ax2.text(xi, h + 1.2, f"{v:+.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(modes, fontsize=9.0)
    ax2.set_ylabel("相对中间窗的额外衰减（pp，正值=退化）", fontsize=9.2, color=INK)
    ax2.set_ylim(min(min(p2_e_lo), min(p3_e_lo)) - 6, max(max(p2_e_hi), max(p3_e_hi)) + 8)
    ax2.set_title("B. E2 位置偏移 / 补零鲁棒性", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax2.legend(frameon=False, fontsize=8.6, loc="upper left")
    _clean_ax(ax2)

    fig.suptitle("ICBHI 官方测试集历史对照：跨设备差异与单侧补零不变性（非独立验证）", fontsize=12.3, fontweight="bold", color=INK, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def fig5_gate_roc_pr(res: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    spr = res["sprsound_external"]
    ic = res["icbhi_historical_ref"]
    p2_all = load_json(PHASE2 / "results.json")["phase2"]
    p2_c4 = p2_all["curves"]["4"]
    p2_g4 = p2_all["gate"]["4"]

    # ROC curves
    ax1.plot(spr["roc_curve"]["fpr"], spr["roc_curve"]["tpr"], color=TEAL, lw=2.3,
             label=f"Phase 3 · SPRSound 外部 (AUC={spr['binary']['roc_auc'][0]*100:.1f}%)")
    ax1.plot(ic["roc_curve"]["fpr"], ic["roc_curve"]["tpr"], color=GOLD, lw=2.2,
             label=f"Phase 3 · ICBHI 历史 (AUC={ic['binary']['roc_auc'][0]*100:.1f}%)")
    if p2_c4:
        fpr2 = [pt["fpr"][0] for pt in p2_c4]
        tpr2 = [pt["tpr"][0] for pt in p2_c4]
        order = np.argsort(fpr2)
        ax1.plot(np.array(fpr2)[order], np.array(tpr2)[order], color=RUST, lw=1.8, linestyle="--",
                 label=f"Phase 2 · ICBHI 历史 (AUC={p2_g4['roc_auc'][0]*100:.1f}%)")
    ax1.plot([0, 1], [0, 1], color="#A0B0B8", lw=1.0, linestyle=":")
    ax1.set_xlabel("假阳性率 FPR（患者等权）", fontsize=9.5, color=INK)
    ax1.set_ylabel("真阳性率 TPR（患者等权）", fontsize=9.5, color=INK)
    ax1.set_title("A. 录音级异常检测 ROC 曲线", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax1.legend(frameon=False, fontsize=8.3, loc="lower right")
    _clean_ax(ax1)

    # PR curves
    ax2.plot(spr["pr_curve"]["recall"], spr["pr_curve"]["precision"], color=TEAL, lw=2.3,
             label=f"Phase 3 · SPRSound 外部 (AP={spr['binary']['ap'][0]*100:.1f}%)")
    ax2.plot(ic["pr_curve"]["recall"], ic["pr_curve"]["precision"], color=GOLD, lw=2.2,
             label=f"Phase 3 · ICBHI 历史 (AP={ic['binary']['ap'][0]*100:.1f}%)")
    if p2_c4:
        r2 = [pt["tpr"][0] for pt in p2_c4]
        p2 = [pt["precision"][0] for pt in p2_c4]
        order = np.argsort(r2)
        ax2.plot(np.array(r2)[order], np.array(p2)[order], color=RUST, lw=1.8, linestyle="--",
                 label=f"Phase 2 · ICBHI 历史 (AP={p2_g4['average_precision'][0]*100:.1f}%)")
    ax2.set_xlabel("召回率 Recall（患者等权）", fontsize=9.5, color=INK)
    ax2.set_ylabel("精确率 Precision（患者等权）", fontsize=9.5, color=INK)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("B. 录音级异常检测 PR 曲线", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax2.legend(frameon=False, fontsize=8.3, loc="lower left")
    _clean_ax(ax2)

    fig.suptitle("录音级区分能力与阈值变化 ROC / PR 对比（Phase 3 vs Phase 2）", fontsize=12.4, fontweight="bold", color=INK, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ablation = load_json(ARTIFACTS / "dev_ablation.json")
    res = load_json(ARTIFACTS / "phase3_results.json")
    fig1_architecture(FIGURES_DIR / "fig1_architecture.png")
    fig2_lodo_ablation(ablation, FIGURES_DIR / "fig2_lodo_ablation.png")
    fig3_external_sprsound(res, FIGURES_DIR / "fig3_external_sprsound.png")
    fig4_icbhi_device_e2(res, FIGURES_DIR / "fig4_icbhi_device_e2.png")
    fig5_gate_roc_pr(res, FIGURES_DIR / "fig5_gate_roc_pr.png")
    for fn in sorted(FIGURES_DIR.glob("fig*.png")):
        print(fn.name, fn.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
