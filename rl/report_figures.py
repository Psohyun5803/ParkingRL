"""
보고서용 그래프 (Unity 없이 실행 가능). analysis/curves/*.csv 만 읽는다.
먼저 python rl/collect_results.py 를 한 번 실행해 curves/*.csv 를 만들어 둘 것.

  python rl/report_figures.py            # 3개 모두
  python rl/report_figures.py e2 e3      # 일부만

출력:
  analysis/fig_E1_long_ppo_a2c.png  PPO·A2C 10M 추가 실험 (성공률 + 난이도, 시드 3개 평균 ± 95% CI)
  analysis/fig_E2_tasks.png         과제 비교 (학습 곡선 + 최종 에피소드 결과 구성)
  analysis/fig_E3_reward.png        동물 대응 보상 설계 비교 (회피형 vs 대기형)
"""
import csv
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURVES = os.path.join(ROOT, "analysis", "curves")
OUT = os.path.join(ROOT, "analysis")
SMOOTH = 0.6
T95_3 = 4.303   # t(0.975, df=2)

# 한글 글꼴: Windows 맑은 고딕 → macOS 애플고딕 → 나눔고딕 → 없으면 기본 글꼴 (한글이 네모로 보일 수 있음)
_installed = {f.name for f in font_manager.fontManager.ttflist}
for _name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
    if _name in _installed:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False

OUTCOME_PARTS = [("성공", "#3C7A4A"), ("충돌·추락", "#C0392B"), ("타임아웃", "#B0B0B0"), ("동물 충돌", "#E3A21A")]


def load(run, key):
    with open(os.path.join(CURVES, f"{run}.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    s = np.array([float(r["step"]) for r in rows if r.get(key)])
    v = np.array([float(r[key]) for r in rows if r.get(key)])
    return s, v


def ema(v):
    out, acc = [], v[0]
    for x in v:
        acc = SMOOTH * acc + (1 - SMOOTH) * x
        out.append(acc)
    return np.array(out)


def final_outcomes(run):
    """결과표와 같은 값: analysis/summary.csv 의 (성공, 충돌·추락, 타임아웃, 동물 충돌) 최종 평균"""
    with open(os.path.join(OUT, "summary.csv"), encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["run_id"] == run)
    keys = ("final_success", "final_collision", "final_timeout", "final_animal_hit")
    return tuple(float(row[k]) if row.get(k) not in (None, "", "nan") else 0.0 for k in keys)


def tidy(ax):
    ax.grid(alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def outcome_bars(ax, items):
    """items: [(라벨, (성공, 충돌, 타임아웃, 동물))] 를 100% 누적 가로 막대로"""
    y = np.arange(len(items))[::-1]
    seen = set()
    for i, (label, vals) in enumerate(items):
        left = 0.0
        for (pname, pcol), val in zip(OUTCOME_PARTS, vals):
            if val <= 0:
                continue
            ax.barh(y[i], val, left=left, color=pcol, height=0.55, label=None if pname in seen else pname)
            seen.add(pname)
            left += val
        ax.text(0.02, y[i], f"{vals[0]:.3f}", va="center", ha="left", color="white", fontsize=10, fontweight="bold")
        ax.text(1.01, y[i], f"실패 {1 - vals[0]:.3f}", va="center", ha="left", fontsize=8.5, color="#555")
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("에피소드 비율 (마지막 1M 스텝)")
    ax.set_title("최종 에피소드 결과 구성", loc="left", fontsize=11)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(n) for n, _ in OUTCOME_PARTS if n in l]
    ax.legend([h[k] for k in order], [l[k] for k in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False, fontsize=8.5, handlelength=1.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# ------------------------------------------------------------------ E1 추가 실험
def fig_e1_long():
    groups = [("perp_ppo_long", "PPO", "#D9772B"), ("perp_a2c_long", "A2C", "#5B6270")]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.2), dpi=200, sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 2], hspace=0.12))
    for ax, key, ylabel, smooth in [(axes[0], "success", "성공률", True), (axes[1], "difficulty", "커리큘럼 난이도", False)]:
        for g, label, color in groups:
            series = [load(f"{g}_s{i}", key) for i in (1, 2, 3)]
            end = min(s[-1] for s, _ in series)
            grid = np.linspace(0, end, 300)
            ys = np.array([np.interp(grid, s, ema(v) if smooth else v) for s, v in series])
            m = ys.mean(0)
            half = T95_3 * ys.std(0, ddof=1) / math.sqrt(3)
            ax.fill_between(grid / 1e6, np.clip(m - half, 0, 1), np.clip(m + half, 0, 1),
                            color=color, alpha=0.18, linewidth=0)
            ax.plot(grid / 1e6, m, color=color, linewidth=2, label=f"{label} 10M (시드 3개)")
        ax.axvline(3, color="#888", linestyle="--", linewidth=1)
        ax.set_ylim(-0.02, 1.04)
        ax.set_ylabel(ylabel)
        tidy(ax)
    axes[0].text(3.08, 0.04, "기존 3M 실험 종료 지점", color="#666", fontsize=9)
    axes[0].legend(loc="upper left", frameon=False)
    axes[0].set_title("PPO·A2C 학습 스텝 10M 추가 실험 (직각 주차)", loc="left", fontsize=12)
    axes[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[1].set_xlabel("학습 스텝 (M)")
    fig.text(0.01, 0.005, "선: 시드 3개 평균 · 음영: 95% 신뢰구간 (0~1로 자름) · 성공률은 지수 이동 평균(0.6)으로 평활화",
             fontsize=8, color="#666")
    return fig, "fig_E1_long_ppo_a2c.png"


# ------------------------------------------------------------------ E2 과제 비교
def fig_e2():
    tasks = [  # run, 라벨, 색
        ("parking_06", "직각 주차", "#1F4E99"),
        ("parallel_01", "평행 주차", "#D9772B"),
        ("revani_ppo_wait_s1", "직각 + 후진 전용 + 동물", "#2E8B57"),
    ]
    fig = plt.figure(figsize=(12, 6), dpi=200)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[3, 2], hspace=0.12, wspace=0.28)
    ax_s = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[1, 0], sharex=ax_s)
    ax_b = fig.add_subplot(gs[:, 1])
    for run, label, color in tasks:
        s, v = load(run, "success")
        ax_s.plot(s / 1e6, ema(v), color=color, linewidth=2, label=label)
        s, v = load(run, "difficulty")
        ax_d.plot(s / 1e6, v, color=color, linewidth=2)
        full = s[np.argmax(v >= 1.0)] / 1e6
        ax_d.plot([full], [1.0], "o", color=color, markersize=6, zorder=5)
        ax_d.text(full + 0.1, 0.9, f"{full:.2f}M", ha="left", va="center", fontsize=8.5, color=color)
    for ax in (ax_s, ax_d):
        ax.set_ylim(-0.02, 1.04)
        tidy(ax)
    ax_s.set_ylabel("성공률")
    ax_s.legend(loc="lower right", frameon=False)
    ax_s.set_title("학습 곡선", loc="left", fontsize=11)
    plt.setp(ax_s.get_xticklabels(), visible=False)
    ax_d.set_ylabel("커리큘럼 난이도")
    ax_d.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_xlabel("학습 스텝 (M)")
    outcome_bars(ax_b, [("직각 주차", final_outcomes("parking_06")),
                        ("평행 주차", final_outcomes("parallel_01")),
                        ("직각 + 후진\n전용 + 동물", final_outcomes("revani_ppo_wait_s1"))])
    fig.suptitle("E2 과제 비교 · ML-Agents PPO 10M (과제별 시드 1개)", x=0.06, ha="left", fontsize=13)
    fig.text(0.06, -0.02, "성공률 곡선은 지수 이동 평균(0.6)으로 평활화 · 점 = 최고 난이도(1.0) 첫 도달 스텝 · 시드 1개라 신뢰구간 없음",
             fontsize=8, color="#666")
    return fig, "fig_E2_tasks.png"


# ------------------------------------------------------------------ E3 보상 설계 비교
def fig_e3():
    runs = [  # run, 라벨, 색, 선 스타일, x 오프셋(M)
        ("reverse_animals_01", "회피형 (10M)", "#8A8F99", "-", 0),
        ("reverse_animals_02", "회피형 이어서 학습 (+10M, 난이도 1.0 고정)", "#4A4F59", "--", 10),
        ("revani_ppo_wait_s1", "대기형 (10M)", "#2E8B57", "-", 0),
    ]
    fig = plt.figure(figsize=(12.5, 6.4), dpi=200)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.8, 1], height_ratios=[3, 1.6, 1.6], hspace=0.14, wspace=0.3)
    ax_s = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[1, 0], sharex=ax_s)
    ax_d = fig.add_subplot(gs[2, 0], sharex=ax_s)
    ax_b = fig.add_subplot(gs[:, 1])
    for run, label, color, ls, off in runs:
        for ax, key, sm in [(ax_s, "success", True), (ax_t, "timeout", True), (ax_d, "difficulty", False)]:
            s, v = load(run, key)
            ax.plot(s / 1e6 + off, ema(v) if sm else v, color=color, linestyle=ls, linewidth=1.9,
                    label=label if ax is ax_s else None)
        if off == 0:   # 커리큘럼으로 학습한 run 만 최고 난이도 도달 표시
            s, v = load(run, "difficulty")
            full = s[np.argmax(v >= 1.0)] / 1e6
            ax_d.plot([full], [1.0], "o", color=color, markersize=5, zorder=5)
            ax_d.text(full + 0.15, 0.82, f"{full:.2f}M", fontsize=8.5, color=color, va="center")
    for ax in (ax_s, ax_t, ax_d):
        ax.axvline(10, color="#bbb", linewidth=0.8)
        tidy(ax)
    ax_s.set_ylim(-0.02, 1.04)
    ax_s.set_ylabel("성공률")
    ax_s.legend(loc="lower right", frameon=False, fontsize=9)
    ax_s.set_title("학습 곡선", loc="left", fontsize=11)
    ax_t.set_ylim(-0.02, 0.85)
    ax_t.set_ylabel("타임아웃률")
    ax_d.set_ylim(-0.05, 1.08)
    ax_d.set_yticks([0, 0.5, 1.0])
    ax_d.set_ylabel("난이도")
    ax_d.set_xlabel("누적 학습 스텝 (M)")
    for ax in (ax_s, ax_t):
        plt.setp(ax.get_xticklabels(), visible=False)
    outcome_bars(ax_b, [("회피형\n10M", final_outcomes("reverse_animals_01")),
                        ("회피형 + 이어서\n학습 (총 20M)", final_outcomes("reverse_animals_02")),
                        ("대기형\n10M", final_outcomes("revani_ppo_wait_s1"))])
    fig.suptitle("E3 동물 대응 보상 설계 비교 · 직각 + 후진 전용 + 동물 과제, ML-Agents PPO (시드 1개)",
                 x=0.06, ha="left", fontsize=13)
    fig.text(0.06, -0.02, "성공률·타임아웃률은 지수 이동 평균(0.6)으로 평활화 · 점 = 최고 난이도(1.0) 첫 도달 스텝 · "
             "이어서 학습은 회피형 10M 모델에서 시작해 10M 지점부터 표시", fontsize=8, color="#666")
    return fig, "fig_E3_reward.png"


FIGS = {"e1": fig_e1_long, "e2": fig_e2, "e3": fig_e3}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(FIGS)):
        fig, fname = FIGS[name.lower()]()
        path = os.path.join(OUT, fname)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"  그래프: {path}")
