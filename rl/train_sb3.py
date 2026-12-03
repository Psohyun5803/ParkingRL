"""
Stable-Baselines3 로 주차 에이전트 학습 / 실행. (연속 행동 알고리즘만)

알고리즘 (모두 연속 행동 [throttle, steer] in [-1, 1]):
  a2c   : A2C   (on-policy)
  ddpg  : DDPG  (off-policy, 결정적 정책 + 탐색 노이즈)
  td3   : TD3   (DDPG 개선판: 쌍둥이 critic + 지연 업데이트)
  sac   : SAC   (off-policy, 엔트로피 최대화)
  ppo   : PPO   (SB3 버전, 비교 기준용)

사용 예 (프로젝트 폴더에서, venv 켠 상태):
  python rl/train_sb3.py --algo ddpg --run-id ddpg_01
  python rl/train_sb3.py --algo a2c  --run-id a2c_01 --steps 3000000
  python rl/train_sb3.py --play results_sb3/ddpg_01/final_model.zip     # 학습된 모델 실행
  tensorboard --logdir results_sb3

실행 후 Unity 에디터에서 ▶ Play 를 누르면 연결된다. (mlagents-learn 과 동시에 쓰지 말 것)
"""
import argparse
import ast
import datetime
import json
import os
import sys

import numpy as np

from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.noise import NormalActionNoise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unity_vec_env import Curriculum, UnityParkingVecEnv  # noqa: E402


# ============================================================ 하이퍼파라미터
NET = dict(net_arch=[256, 256])

OFF_POLICY = dict(
    learning_rate=3e-4, buffer_size=500_000, learning_starts=20_000, batch_size=256,
    tau=0.005, gamma=0.99, train_freq=1, gradient_steps=2,
)

ALGOS = {
    "a2c": dict(
        cls=A2C, noise=False,
        kwargs=dict(
            learning_rate=3e-4, n_steps=16, gamma=0.99, gae_lambda=0.95,
            ent_coef=0.005, vf_coef=0.5, max_grad_norm=0.5, policy_kwargs=dict(NET),
        ),
    ),
    "ddpg": dict(cls=DDPG, noise=True, kwargs=dict(OFF_POLICY, policy_kwargs=dict(NET))),
    "td3": dict(cls=TD3, noise=True, kwargs=dict(OFF_POLICY, policy_kwargs=dict(NET))),
    "sac": dict(cls=SAC, noise=False, kwargs=dict(OFF_POLICY, ent_coef="auto", policy_kwargs=dict(NET))),
    "ppo": dict(
        cls=PPO, noise=False,
        kwargs=dict(
            learning_rate=3e-4, n_steps=2048, batch_size=1024, n_epochs=3, gamma=0.99,
            gae_lambda=0.95, clip_range=0.2, ent_coef=0.005, policy_kwargs=dict(NET),
        ),
    ),
}


# ============================================================ 기록 콜백
class ParkingLogCallback(BaseCallback):
    """Unity 의 성공률/충돌률 + 커리큘럼 단계를 TensorBoard 에 기록 (summary_freq 스텝마다)"""

    def __init__(self, venv: UnityParkingVecEnv, summary_freq: int = 20_000):
        super().__init__()
        self.venv = venv
        self.summary_freq = summary_freq
        self._last = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.summary_freq:
            self._last = self.num_timesteps
            stats = self.venv.pop_unity_stats()
            for k, v in stats.items():
                self.logger.record(k, v)
            self.logger.record("Parking/CurriculumDifficulty", self.venv.difficulty)
            ep_r = float("nan")
            if len(self.model.ep_info_buffer) > 0:
                ep_r = float(np.mean([e["r"] for e in self.model.ep_info_buffer]))
                self.logger.record("rollout/ep_rew_mean", ep_r)
                self.logger.record("rollout/ep_len_mean", float(np.mean([e["l"] for e in self.model.ep_info_buffer])))
            sr = stats.get("Parking/SuccessRate", float("nan"))
            print(f"[{self.num_timesteps:>9,d}] difficulty={self.venv.difficulty:.2f}  "
                  f"success={sr:.3f}  ep_reward={ep_r:.2f}")
            self.logger.dump(self.num_timesteps)
        return True


# ============================================================ 메인
def train(args):
    spec = ALGOS[args.algo]
    out_dir = os.path.join("results_sb3", args.run_id)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "algo.txt"), "w") as f:
        f.write(args.algo)

    curriculum = None if args.no_curriculum else Curriculum(threshold=args.curriculum_threshold)
    env = UnityParkingVecEnv(
        file_name=args.env, time_scale=args.time_scale,
        curriculum=curriculum, fixed_difficulty=args.difficulty, seed=args.seed,
        no_graphics=args.no_graphics, worker_id=args.worker_id,
    )

    kwargs = dict(spec["kwargs"])
    kwargs["policy_kwargs"] = dict(kwargs["policy_kwargs"])  # SB3 가 내부에서 수정하므로 복사
    for kv in args.set:   # --set key=value 로 하이퍼파라미터 실험
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        kwargs[k] = v

    # 보고서용: 이 run 의 설정(하이퍼파라미터, 시드, 스텝 수 등)을 기록
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(algo=args.algo, run_id=args.run_id, seed=args.seed, steps=args.steps,
                       noise=args.noise if spec["noise"] else None,
                       curriculum=None if args.no_curriculum else dict(threshold=args.curriculum_threshold),
                       fixed_difficulty=args.difficulty, hyperparameters=kwargs,
                       started=datetime.datetime.now().isoformat(timespec="seconds")),
                  f, indent=2, ensure_ascii=False, default=str)

    if spec["noise"]:
        kwargs["action_noise"] = NormalActionNoise(mean=np.zeros(2), sigma=args.noise * np.ones(2))

    model = spec["cls"]("MlpPolicy", env, verbose=1, tensorboard_log=out_dir, seed=args.seed,
                        device="cpu", **kwargs)
    print(f">>> {args.algo.upper()} 학습 시작: 총 {args.steps:,} 스텝, 결과 -> {out_dir}")

    callbacks = CallbackList([
        ParkingLogCallback(env, summary_freq=args.summary_freq),
        CheckpointCallback(save_freq=max(args.checkpoint_freq // env.num_envs, 1),
                           save_path=out_dir, name_prefix="ckpt"),
    ])
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name=args.algo,
                    log_interval=10 ** 9)  # 콘솔/TB 기록은 ParkingLogCallback 이 담당
        with open(os.path.join(out_dir, "completed.txt"), "w") as f:   # 끝까지 학습했다는 표시
            f.write(f"{model.num_timesteps}\n{datetime.datetime.now().isoformat(timespec='seconds')}\n")
    except KeyboardInterrupt:
        print(">>> 중단됨 (Ctrl+C) - 현재 모델 저장")
    finally:
        model.save(os.path.join(out_dir, "final_model"))
        print(f">>> 저장: {os.path.join(out_dir, 'final_model.zip')}")
        env.close()   # Unity 와 연결을 정상 종료해야 에디터가 멈추지 않음


def play(args):
    # 학습 시 저장한 algo.txt 로 알고리즘 판별 (없으면 --algo 사용)
    algo = args.algo
    algo_file = os.path.join(os.path.dirname(os.path.abspath(args.play)), "algo.txt")
    if os.path.exists(algo_file):
        with open(algo_file) as f:
            algo = f.read().strip()
    if algo not in ALGOS:
        sys.exit(f"지원하지 않는 알고리즘: {algo} (가능: {', '.join(ALGOS)})")
    cls = ALGOS[algo]["cls"]

    env = UnityParkingVecEnv(file_name=args.env, time_scale=args.time_scale,
                             fixed_difficulty=1.0 if args.difficulty is None else args.difficulty)
    model = cls.load(args.play, device="cpu")
    print(f">>> {cls.__name__} 모델 실행 (deterministic). Ctrl+C 로 종료")
    obs = env.reset()
    n_ep = 0
    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, done, infos = env.step(action)
            for i in np.where(done)[0]:
                n_ep += 1
                ep = infos[i]["episode"]
                print(f"episode {n_ep}: return={ep['r']:.2f}, length={ep['l']}")
            if n_ep and n_ep % 50 == 0:
                stats = env.pop_unity_stats()
                if stats:
                    print("   Unity stats:", {k: round(v, 3) for k, v in stats.items()})
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=list(ALGOS), default="ddpg")
    p.add_argument("--run-id", default=None)
    p.add_argument("--steps", type=int, default=3_000_000, help="총 학습 스텝 (모든 에이전트 결정 합계)")
    p.add_argument("--env", default=None, help="빌드된 Unity 실행파일 경로 (없으면 에디터 연결)")
    p.add_argument("--time-scale", type=float, default=20.0)
    p.add_argument("--no-graphics", action="store_true")
    p.add_argument("--worker-id", type=int, default=0,
                   help="실행 파일(--env)을 여러 개 동시에 돌릴 때 서로 다른 값 (포트 5005+id)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-curriculum", action="store_true", help="커리큘럼 없이 학습")
    p.add_argument("--curriculum-threshold", type=float, default=1.5)
    p.add_argument("--difficulty", type=float, default=None, help="난이도 고정 (커리큘럼 무시)")
    p.add_argument("--noise", type=float, default=0.3, help="DDPG/TD3 탐색 노이즈 표준편차")
    p.add_argument("--summary-freq", type=int, default=20_000)
    p.add_argument("--checkpoint-freq", type=int, default=500_000)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="하이퍼파라미터 덮어쓰기 (예: --set learning_rate=1e-4 batch_size=512)")
    p.add_argument("--play", default=None, help="학습된 모델 zip 경로 -> 실행 모드")
    args = p.parse_args()

    if args.play:
        if args.time_scale == 20.0:
            args.time_scale = 1.0
        play(args)
    else:
        args.run_id = args.run_id or f"{args.algo}_01"
        train(args)


if __name__ == "__main__":
    main()
