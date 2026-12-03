"""
E1 알고리즘 비교 자동 실행: PPO / A2C / SAC / TD3 / DDPG x 시드 1,2,3 (직각주차, SB3, 같은 스텝 수)

준비 (한 번만):
  Unity 메뉴  Parking > Build Standalone Player (직각주차 9 envs, 알고리즘 비교용)
  → Builds/ParkingTraining9/ParkingTraining.exe 생성

실행 (프로젝트 폴더, venv 켠 상태):
  python rl/run_algo_compare.py                       # 15개 run, 2개씩 동시에
  python rl/run_algo_compare.py --parallel 3          # 3개씩 동시에 (CPU 8코어 기준 3 정도까지)
  python rl/run_algo_compare.py --algos sac td3 --seeds 1   # 일부만
  python rl/run_algo_compare.py --dry-run             # 실행할 명령만 출력

- run 이름: perp_<algo>_base_s<seed>  → rl/collect_results.py 가 자동으로 그룹/시드 인식
- 이미 끝난 run (results_sb3/<run>/completed.txt 있음) 은 건너뜀 → 중간에 꺼도 다시 실행하면 이어서 진행
- 끝나지 않은 run 은 처음부터 다시 학습 (기존 폴더는 <run>_failed_<시각> 으로 옮김)
- 각 run 의 출력은 results_sb3/<run>/train.log
- 다 끝나면: python rl/collect_results.py --groups perp_ppo_base,perp_a2c_base,perp_sac_base,perp_td3_base,perp_ddpg_base --name E1_algo
"""
import argparse
import datetime
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EXE = os.path.join(ROOT, "Builds", "ParkingTraining9", "ParkingTraining.exe")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algos", nargs="+", default=["ppo", "a2c", "sac", "td3", "ddpg"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=3_000_000)
    p.add_argument("--parallel", type=int, default=2, help="동시에 돌릴 run 수")
    p.add_argument("--env", default=DEFAULT_EXE, help="Unity 실행 파일")
    p.add_argument("--variant", default="base", help="run 이름의 설정 부분 (perp_<algo>_<variant>_s<seed>)")
    p.add_argument("--extra", default="", help="train_sb3.py 에 그대로 넘길 인자 (예: \"--set learning_rate=1e-4\")")
    p.add_argument("--worker-start", type=int, default=1,
                   help="첫 worker 번호 (실행기 여러 개를 동시에 돌릴 때 포트가 겹치지 않게)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if not os.path.exists(args.env) and not args.dry_run:
        sys.exit(f"Unity 실행 파일이 없습니다: {args.env}\n"
                 "Unity 메뉴 Parking > Build Standalone Player (직각주차 9 envs, 알고리즘 비교용) 를 먼저 실행하세요.")

    # 시드를 바깥 루프로: 시드 1 의 모든 알고리즘이 먼저 끝나야 중간에 멈춰도 비교 가능
    queue = []
    for seed in args.seeds:
        for algo in args.algos:
            run_id = f"perp_{algo}_{args.variant}_s{seed}"
            out = os.path.join(ROOT, "results_sb3", run_id)
            if os.path.exists(os.path.join(out, "completed.txt")):
                print(f"  [완료됨, 건너뜀] {run_id}")
                continue
            queue.append((run_id, algo, seed))
    print(f">>> 실행할 run {len(queue)}개, 동시에 {args.parallel}개, 각 {args.steps:,} 스텝")

    running = {}            # worker_id -> (Popen, run_id, start_time, logfile)
    # worker 0(포트 5004) 은 에디터용으로 비워 둠
    free_workers = list(range(max(args.worker_start, 1), max(args.worker_start, 1) + args.parallel))
    failed = []
    while queue or running:
        while queue and free_workers:
            run_id, algo, seed = queue.pop(0)
            wid = free_workers.pop(0)
            out = os.path.join(ROOT, "results_sb3", run_id)
            if os.path.exists(out) and not args.dry_run:   # 끝나지 않은 이전 시도
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                shutil.move(out, f"{out}_failed_{stamp}")
            cmd = [sys.executable, os.path.join(ROOT, "rl", "train_sb3.py"),
                   "--algo", algo, "--run-id", run_id, "--seed", str(seed), "--steps", str(args.steps),
                   "--env", args.env, "--no-graphics", "--worker-id", str(wid)] + args.extra.split()
            print(f"  [시작] {run_id}  (worker {wid})")
            if args.dry_run:
                print("        " + " ".join(cmd))
                free_workers.append(wid)
                continue
            os.makedirs(out, exist_ok=True)
            log = open(os.path.join(out, "train.log"), "w", encoding="utf-8")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            running[wid] = (proc, run_id, time.time(), log)

        if args.dry_run:
            break
        time.sleep(10)
        for wid, (proc, run_id, t0, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            hours = (time.time() - t0) / 3600
            ok = os.path.exists(os.path.join(ROOT, "results_sb3", run_id, "completed.txt"))
            print(f"  [{'완료' if ok else '실패'}] {run_id}  {hours:.2f}h  (exit {proc.returncode})")
            if not ok:
                failed.append(run_id)
            del running[wid]
            free_workers.append(wid)

    if failed:
        print(f">>> 실패한 run: {', '.join(failed)}  → 각 폴더의 train.log 확인 후 다시 실행하면 이어서 진행")
    print(">>> 끝. 결과 정리: python rl/collect_results.py --groups "
          + ",".join(f"perp_{a}_{args.variant}" for a in args.algos) + f" --name E1_{args.variant}")


if __name__ == "__main__":
    main()
