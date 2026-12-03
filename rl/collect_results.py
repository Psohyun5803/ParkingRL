"""
실험 결과 집계 -> 표(CSV/Markdown) + 학습 곡선 그래프(시드 평균 ± 95% 신뢰구간)

  python rl/collect_results.py                       # experiments/registry.csv + 이름 규칙에 맞는 run 전부
  python rl/collect_results.py --last 1000000        # 최종 성능 = 마지막 1M 스텝 평균 (기본)
  python rl/collect_results.py --groups perp_ppo_base,perp_sac_base --name algo_compare

입력
  - results/<run_id>/            (ML-Agents, mlagents-learn)
  - results_sb3/<run_id>/        (Stable-Baselines3, rl/train_sb3.py)
  - experiments/registry.csv     run 메타데이터 (layout, algo, group, seed, include ...)
    registry 에 없어도 run_id 가 <layout>_<algo>_<variant>_s<seed> 형식이면 자동 인식
    예) perp_ppo_base_s1, par_sac_lr1e-4_s2, revani_ppo_base_s3

출력 (analysis/)
  - curves/<run_id>.csv     스텝별 지표
  - summary.csv             run 별 최종 성능
  - group_summary.csv       그룹(같은 설정, 다른 시드) 별 평균 / 표준편차 / 95% CI
  - results_table.md        보고서에 붙여넣을 표
  - fig_<name>_<metric>.png 학습 곡선 (그룹 평균 + 95% CI 음영)
"""
import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")

# 지표 이름 -> TensorBoard 태그 후보 (ML-Agents, SB3 순)
METRICS = {
    "reward":      ["Environment/Cumulative Reward", "rollout/ep_rew_mean"],
    "ep_length":   ["Environment/Episode Length", "rollout/ep_len_mean"],
    "success":     ["Parking/SuccessRate"],
    "collision":   ["Parking/CollisionRate"],
    "timeout":     ["Parking/TimeoutRate"],
    "animal_hit":  ["Parking/AnimalHitRate"],
    "wait_sec":    ["Parking/WaitSeconds"],
    "difficulty":  ["Parking/Difficulty", "Parking/CurriculumDifficulty"],
}
FINAL_METRICS = ["success", "collision", "timeout", "animal_hit", "wait_sec", "reward", "ep_length"]
PLOT_METRICS = ["success", "reward", "collision", "difficulty"]
LABELS = {"success": "Success rate", "reward": "Episode reward", "collision": "Collision rate",
          "timeout": "Timeout rate", "animal_hit": "Animal-hit rate",
          "ep_length": "Episode length (steps)", "difficulty": "Curriculum difficulty"}

NAME_RE = re.compile(r"^(?P<layout>perp|par|revani)_(?P<algo>[a-z0-9]+)_(?P<variant>[A-Za-z0-9.\-]+)_s(?P<seed>\d+)$")
LAYOUT_NAMES = {"perp": "perpendicular", "par": "parallel", "revani": "reverse_animals"}

# 95% 양측 t 분포 임계값 (자유도 1..30), 그 이상은 1.96
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t95(n):
    df = n - 1
    if df < 1:
        return float("nan")
    return T95[df - 1] if df <= 30 else 1.96


def mean_ci(values):
    v = np.array([x for x in values if x is not None and not math.isnan(x)], dtype=float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    m = float(v.mean())
    if n == 1:
        return m, float("nan"), float("nan"), 1
    sd = float(v.std(ddof=1))
    return m, sd, t95(n) * sd / math.sqrt(n), n


# ------------------------------------------------------------------ run 목록
def load_registry():
    path = os.path.join(ROOT, "experiments", "registry.csv")
    runs = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(r for r in f if not r.startswith("#")):
                runs[row["run_id"]] = row
    return runs


def discover_runs():
    reg = load_registry()
    runs = dict(reg)
    for fw, base in (("mlagents", "results"), ("sb3", "results_sb3")):
        for d in sorted(glob.glob(os.path.join(ROOT, base, "*"))):
            rid = os.path.basename(d)
            if not os.path.isdir(d) or rid in runs:
                continue
            # SB3 run 은 끝까지 학습한 것만 (학습 중인 run 의 중간값이 섞이지 않게)
            if fw == "sb3" and not os.path.exists(os.path.join(d, "completed.txt")):
                continue
            m = NAME_RE.match(rid)
            if m:
                runs[rid] = dict(run_id=rid, framework=fw, layout=LAYOUT_NAMES[m["layout"]],
                                 algo=m["algo"], group=f'{m["layout"]}_{m["algo"]}_{m["variant"]}',
                                 seed=m["seed"], init_from="", include="1", notes="(auto)")
    for r in runs.values():
        base = "results_sb3" if r.get("framework") == "sb3" else "results"
        r["dir"] = os.path.join(ROOT, base, r["run_id"])
    return runs


# ------------------------------------------------------------------ TensorBoard 읽기
def read_scalars(run_dir):
    """run 폴더 아래 모든 event 파일을 읽어 {tag: {step: value}} (resume 으로 파일이 여러 개여도 합침)"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    data = defaultdict(dict)
    wall = []
    files = sorted(glob.glob(os.path.join(run_dir, "**", "events.out.tfevents.*"), recursive=True),
                   key=os.path.getmtime)
    for fpath in files:
        ea = EventAccumulator(fpath, size_guidance={"scalars": 0})
        ea.Reload()
        times = []
        for tag in ea.Tags().get("scalars", []):
            for e in ea.Scalars(tag):
                data[tag][e.step] = e.value
                times.append(e.wall_time)
        if times:
            wall.append(max(times) - min(times))
    return data, sum(wall)


def metric_series(data, name):
    for tag in METRICS[name]:
        if tag in data and data[tag]:
            steps = np.array(sorted(data[tag]))
            return steps, np.array([data[tag][s] for s in steps])
    return None, None


def summarize_run(run, last_steps):
    data, wall_sec = read_scalars(run["dir"])
    series = {k: metric_series(data, k) for k in METRICS}
    s_steps, _ = series["reward"] if series["reward"][0] is not None else series["success"]
    if s_steps is None:
        return None, None
    total = int(s_steps.max())
    out = dict(run_id=run["run_id"], framework=run.get("framework", ""), layout=run.get("layout", ""),
               algo=run.get("algo", ""), group=run.get("group", ""), seed=run.get("seed", ""),
               total_steps=total, wall_hours=round(wall_sec / 3600, 2))

    # 커리큘럼이 최종 난이도(1.0)에 처음 도달한 스텝
    d_steps, d_vals = series["difficulty"]
    full_step = None
    if d_steps is not None:
        hit = np.where(d_vals >= 0.999)[0]
        full_step = int(d_steps[hit[0]]) if len(hit) else None
    out["steps_to_full_difficulty"] = full_step if full_step is not None else ""

    # 최종 성능: 마지막 last_steps 구간 평균 (최종 난이도 구간만)
    lo = total - last_steps
    if full_step is not None:
        lo = max(lo, full_step)
    for k in FINAL_METRICS:
        st, va = series[k]
        if st is None:
            out[f"final_{k}"] = ""
            continue
        mask = st >= lo
        out[f"final_{k}"] = round(float(va[mask].mean()), 4) if mask.any() else ""
    st, va = series["success"]
    out["best_success"] = round(float(va.max()), 4) if st is not None else ""

    # 곡선 CSV
    all_steps = sorted(set().union(*[set(s) for s, _ in series.values() if s is not None]))
    curves = {k: dict(zip(s.tolist(), v.tolist())) for k, (s, v) in series.items() if s is not None}
    return out, (all_steps, curves)


# ------------------------------------------------------------------ 그래프
def plot_groups(group_curves, metric, path, title, smooth):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    drew = False
    for gname, runs in sorted(group_curves.items()):
        series = [(np.array(sorted(c[metric])), np.array([c[metric][s] for s in sorted(c[metric])]))
                  for c in runs if metric in c and c[metric]]
        if not series:
            continue
        end = min(s[-1] for s, _ in series)
        grid = np.linspace(0, end, 200)
        ys = []
        for s, v in series:
            if smooth > 0:   # 지수 이동 평균 (TensorBoard smoothing 과 같은 방식)
                sm, acc = [], v[0]
                for x in v:
                    acc = smooth * acc + (1 - smooth) * x
                    sm.append(acc)
                v = np.array(sm)
            ys.append(np.interp(grid, s, v))
        ys = np.array(ys)
        m = ys.mean(axis=0)
        n = len(ys)
        line, = ax.plot(grid / 1e6, m, label=f"{gname} (n={n})", linewidth=1.6)
        if n > 1:
            half = t95(n) * ys.std(axis=0, ddof=1) / math.sqrt(n)
            lo, hi = m - half, m + half
            if metric in ("success", "collision", "timeout", "animal_hit", "difficulty"):   # 비율/난이도는 0~1 범위로 자름
                lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
            ax.fill_between(grid / 1e6, lo, hi, color=line.get_color(), alpha=0.2, linewidth=0)
        drew = True
    if not drew:
        plt.close(fig)
        return False
    ax.set_xlabel("Environment steps (M)")
    ax.set_ylabel(LABELS.get(metric, metric))
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ 메인
def fmt(m, half):
    if isinstance(m, float) and math.isnan(m):
        return "-"
    return f"{m:.3f}" if (isinstance(half, float) and math.isnan(half)) else f"{m:.3f} ± {half:.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--last", type=int, default=1_000_000, help="최종 성능 평균 구간 (스텝)")
    p.add_argument("--groups", default="", help="그래프에 넣을 그룹 (쉼표 구분). 비우면 layout 별로 전부")
    p.add_argument("--name", default="", help="그래프 파일 이름 접두어")
    p.add_argument("--smooth", type=float, default=0.6, help="곡선 EMA smoothing (0~0.99)")
    p.add_argument("--all", action="store_true", help="include=0 인 run 도 포함")
    p.add_argument("--exclude", default="", help="집계에서 뺄 run_id 정규식 (예: \"lr1e|clip0\")")
    args = p.parse_args()

    os.makedirs(os.path.join(OUT, "curves"), exist_ok=True)
    runs = discover_runs()
    rows, curves_by_run = [], {}
    for rid, run in sorted(runs.items()):
        if not os.path.isdir(run["dir"]):
            print(f"  [skip] {rid}: 폴더 없음")
            continue
        if run.get("include", "1") != "1" and not args.all:
            continue
        if args.exclude and re.search(args.exclude, rid):
            continue
        summary, curves = summarize_run(run, args.last)
        if summary is None:
            print(f"  [skip] {rid}: TensorBoard 기록 없음")
            continue
        rows.append(summary)
        curves_by_run[rid] = curves[1]
        steps, cdict = curves
        with open(os.path.join(OUT, "curves", f"{rid}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            keys = list(cdict)
            w.writerow(["step"] + keys)
            for s in steps:
                w.writerow([s] + [cdict[k].get(s, "") for k in keys])
        print(f"  {rid:24s} steps={summary['total_steps']:>10,}  success={summary['final_success']}")

    if not rows:
        print("집계할 run 이 없습니다.")
        return

    # run 별 표
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # 그룹(시드 묶음) 별 평균 ± 95% CI
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"] or r["run_id"]].append(r)
    gcols = ["group", "layout", "algo", "n_seeds", "seeds"]
    grows = []
    for g, rs in sorted(groups.items()):
        gr = dict(group=g, layout=rs[0]["layout"], algo=rs[0]["algo"], n_seeds=len(rs),
                  seeds=" ".join(str(r["seed"]) for r in rs))
        for k in FINAL_METRICS + ["steps_to_full_difficulty", "wall_hours"]:
            vals = [r[f"final_{k}"] if f"final_{k}" in r else r[k] for r in rs]
            vals = [float(v) for v in vals if v != ""]
            m, sd, half, n = mean_ci(vals)
            gr[f"{k}_mean"], gr[f"{k}_std"], gr[f"{k}_ci95"] = m, sd, half
        grows.append(gr)
    gkeys = gcols + [k for k in grows[0] if k not in gcols]
    with open(os.path.join(OUT, "group_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=gkeys)
        w.writeheader()
        w.writerows(grows)

    # Markdown 표
    with open(os.path.join(OUT, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(f"최종 성능 = 마지막 {args.last/1e6:g}M 스텝(최종 난이도 구간) 평균, "
                "값 = 시드 평균 ± 95% 신뢰구간 (t 분포)\n\n")
        f.write("| Group | Layout | Algo | Seeds | Success | Collision | Timeout | Animal hit | Reward | Steps to full difficulty | Hours |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for g in grows:
            sfd = g["steps_to_full_difficulty_mean"]
            f.write(f"| {g['group']} | {g['layout']} | {g['algo']} | {g['n_seeds']} | "
                    f"{fmt(g['success_mean'], g['success_ci95'])} | {fmt(g['collision_mean'], g['collision_ci95'])} | "
                    f"{fmt(g['timeout_mean'], g['timeout_ci95'])} | {fmt(g['animal_hit_mean'], g['animal_hit_ci95'])} | "
                    f"{fmt(g['reward_mean'], g['reward_ci95'])} | "
                    f"{'-' if math.isnan(sfd) else f'{sfd/1e6:.2f}M'} | {g['wall_hours_mean']:.1f} |\n")

    # 그래프
    sel = [s for s in args.groups.split(",") if s]
    if sel:
        sets = {args.name or "selected": sel}
    else:
        sets = defaultdict(list)
        for g, rs in groups.items():
            sets[rs[0]["layout"] or "misc"].append(g)
    for set_name, gnames in sets.items():
        gc = {g: [curves_by_run[r["run_id"]] for r in groups[g]] for g in gnames if g in groups}
        for metric in PLOT_METRICS:
            path = os.path.join(OUT, f"fig_{set_name}_{metric}.png")
            if plot_groups(gc, metric, path, f"{set_name}: {LABELS[metric]}", args.smooth):
                print(f"  그래프: {os.path.relpath(path, ROOT)}")

    print(f"\n완료 -> {os.path.relpath(OUT, ROOT)}/ (summary.csv, group_summary.csv, results_table.md, fig_*.png)")


if __name__ == "__main__":
    main()
