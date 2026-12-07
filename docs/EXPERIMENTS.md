# 실험 기록 (보고서용)

보고서에 들어갈 **실험 셋업 / 환경 / 평가 지표 / 결과 / 비교 / 시드 신뢰구간** 관련 값을 한곳에 모아 둔 문서.
결과 숫자는 직접 적지 말고 `python rl/collect_results.py` 로 다시 뽑는다 (→ `analysis/`).

---

## 1. 실험 환경 (Setup)

| 항목 | 값 |
|---|---|
| CPU | AMD Ryzen 7 2700 (8코어 16스레드) |
| RAM | 32 GB |
| GPU | 사용 안 함 (PyTorch CPU 빌드) |
| OS | Windows 10 Home 22H2 (10.0.19045) |
| 시뮬레이터 | Unity 6000.6.7f1 (URP), PhysX, Fixed Timestep 0.02 s |
| RL 프레임워크 | Unity ML-Agents 4.0.0 (Unity 패키지, 일부 수정) / mlagents 1.1.0 (Python) |
| 비교 알고리즘 | Stable-Baselines3 2.4.1, gymnasium 1.0.0 |
| 딥러닝 | PyTorch 2.2.2 (CPU) |
| 병렬 환경 | 한 씬에 환경 9개 복제 (9 agents 동시 학습), time scale 20 |
| Python 패키지 전체 | `requirements.txt` |

## 2. 환경 정의 (MDP)

### 2.1 과제 (Layout)

| Layout | 씬 | 칸 크기 (폭 x 길이) | 칸 수 | Max step | 성공 방향 | 장애물 |
|---|---|---|---|---|---|---|
| 직각주차 `perpendicular` | `Assets/Scenes/ParkingTraining.unity` | 1.6 x 2.6 m | 7 | 3000 | 전면/후면 모두 | 주차된 차 (칸마다 확률 0.7), 벽 |
| 평행주차 `parallel` | `Assets/Scenes/ParallelParkingTraining.unity` | 1.6 x 3.0 m | 5 | 4000 | 양방향 | 주차된 차, 연석/벽 |
| 후진주차 + 동물 `reverse_animals` | `Assets/Scenes/ReverseParkingAnimals.unity` | 1.6 x 2.6 m | 7 | 4000 | **후진만** | 주차된 차, 벽, 강아지/고양이 1~3마리 (0.4~1.0 m/s 이동, 차가 오면 회피) |

- 주차장: 20 x 20 m, 차 길이 약 1.89 m
- 차량: 최고속도 전진 4 m/s / 후진 2.5 m/s, 최대 조향각 35°, 축거 1.02 m

### 2.2 행동 (Action) — 연속 2차원, [-1, 1]
- `throttle` (+ 전진 / − 후진), `steer` (+ 오른쪽 / − 왼쪽)
- Decision Period 5 (0.1 s 마다 행동 결정, 사이에는 직전 행동 유지)

### 2.3 관측 (Observation)
- 벡터 6차원: 목표 칸까지 상대 위치 (x, z; /10 정규화), 상대 방향 (sin, cos), 속도, 조향각
- RayPerceptionSensor3D: 360° 전방위, 길이 8 m
  - 직각/평행: 17개 광선, 태그 없이 거리만 감지
  - 동물 버전: 25개 광선, `Animal` 태그 구분, 관측 2프레임 스택 (움직임 방향 파악)

### 2.4 보상 (Reward)
| 항목 | 값 |
|---|---|
| 시간 패널티 | 매 스텝 −1 / MaxStep. 단, 동물 버전에서 **차가 멈춰 있고 진행 방향 BoxCast(차 폭, 범퍼에서 2.5 m)에 가장 먼저 걸린 것이 동물이면 면제** (기다리기) |
| Potential shaping | Φ = −0.2·거리 + 0.5·w·정렬도, w = clamp(1 − 거리/3m), 매 스텝 Φ(t) − Φ(t−1) |
| 선 밟기 | 칸 안에서 선을 밟고 있으면 초당 −0.1 |
| 주차 성공 | +2 × (1 − 0.5·각도오차/허용각) 후 종료 |
| 충돌 (벽/차) / 추락 | −1 후 종료 |
| 동물 충돌 (차 잘못) | −2 후 종료. 차 속도를 차 중심→접촉점 방향에 투영한 값이 0.15 m/s 이상일 때만 (차가 동물 쪽으로 움직여 박음) |
| 동물이 와서 박음 | 벌점 없음, 계속 진행 (멈춘 차 / 옆구리 접촉). 횟수만 `Parking/AnimalBumps` 로 기록. 붙은 채로 차가 그쪽으로 밀면 그때 차 잘못 |

### 2.5 성공 조건 / 커리큘럼
환경 파라미터 `difficulty` 0 → 1 로 쉬운 조건에서 실제 조건으로 선형 보간.

| | difficulty = 0 | difficulty = 1 (최종) |
|---|---|---|
| 시작 위치 | 목표 칸 바로 앞 (평행: 칸 옆 차로), 칸 방향 ±15° | 주차장 아무 곳, 아무 방향 |
| 칸 중심까지 거리 | < 0.8 m | < 0.35 m |
| 각도 오차 | < 30° | < 5° |
| 선 여유 | 0.3 m 넘어도 허용 | 선에 닿으면 안 됨 |
| 정지 속도 | < 0.8 m/s | < 0.3 m/s |
| 동물 (동물 버전) | 1마리, 0.3~0.6 m/s | 3마리, 0.4~1.0 m/s |

커리큘럼 단계: L0(0) → L1(0.25) → L2(0.5) → L3(0.75) → L4(1.0).
평균 보상이 1.5를 넘으면 다음 단계 (최소 200 에피소드). `config/car_parking.yaml`

## 3. 평가 지표 (Evaluation metric)

| 지표 | 정의 | TensorBoard 태그 |
|---|---|---|
| **Success rate** | 끝난 에피소드 중 주차 성공 비율 | `Parking/SuccessRate` |
| Collision rate | 벽/차 충돌 또는 추락으로 끝난 비율 | `Parking/CollisionRate` |
| Timeout rate | Max step 안에 못 끝낸 비율 | `Parking/TimeoutRate` |
| Animal-hit rate | 동물과 충돌한 비율 (동물 버전만) | `Parking/AnimalHitRate` |
| Wait seconds | 에피소드당 동물 때문에 멈춰 기다린 시간 (동물 버전만) | `Parking/WaitSeconds` |
| Episode reward | 에피소드 누적 보상 평균 | `Environment/Cumulative Reward` (SB3: `rollout/ep_rew_mean`) |
| Episode length | 에피소드 길이 (짧을수록 빨리 주차) | `Environment/Episode Length` |
| Steps to full difficulty | 커리큘럼이 difficulty 1.0 에 도달한 스텝 (학습 속도) | `Parking/Difficulty` |
| Wall-clock time | 학습 시간 (시간) | event 파일 시각 |

- **최종 성능** = 학습 마지막 1M 스텝 중 difficulty = 1 인 구간의 평균 (`--last` 로 변경)
- 스텝 = 전체 에이전트(9개)의 결정 횟수 합. 1 스텝 = 0.1 s 시뮬레이션
- 같은 설정을 **시드 3개 이상**으로 반복해서 평균 ± 95% 신뢰구간으로 보고
  - CI = t(0.975, n−1) · s / √n (s = 시드 간 표본 표준편차)
  - 그래프의 음영은 스텝마다 계산한 시드 간 95% CI

## 4. 하이퍼파라미터

### 4.1 ML-Agents PPO (`config/car_parking.yaml`)
| 항목 | 값 |
|---|---|
| batch_size / buffer_size | 1024 / 20480 |
| learning_rate | 3e-4, linear decay |
| beta (entropy) | 5e-3 |
| epsilon (clip) | 0.2 |
| lambda (GAE) / gamma | 0.95 / 0.99 |
| num_epoch | 3 |
| network | 256 x 2 층, 입력 정규화 |
| time_horizon | 128 |
| max_steps | 10M |

Fine-tune (`config/car_parking_finetune.yaml`): lr 1.5e-4, beta 3e-3, difficulty 1.0 고정, 10M.

### 4.2 Stable-Baselines3 (`rl/train_sb3.py`, 실행마다 `results_sb3/<run>/config.json` 에 자동 저장)
| | PPO | A2C | SAC | TD3 | DDPG |
|---|---|---|---|---|---|
| learning_rate | 3e-4 | 3e-4 | 3e-4 | 3e-4 | 3e-4 |
| network | 256x2 | 256x2 | 256x2 | 256x2 | 256x2 |
| 기타 | n_steps 2048, batch 1024, epochs 3, clip 0.2, ent 0.005 | n_steps 16, ent 0.005 | buffer 500k, batch 256, τ 0.005, learning_starts 20k, grad_steps 2, ent auto | SAC 와 같은 off-policy 설정 + 노이즈 σ 0.3 | TD3 와 같음 |

하이퍼파라미터 실험은 `--set key=value` 로 덮어쓴다. 예: `--set learning_rate=1e-4`

## 5. 실험 계획

### run 이름 규칙 (이 규칙을 지키면 자동 집계)
`<layout>_<algo>_<variant>_s<seed>`
- layout: `perp` / `par` / `revani`
- variant: `base`, `lr1e-4`, `nocurr` 같은 설정 이름 (밑줄 `_` 쓰지 말 것)
- seed: 1, 2, 3 … (**반드시 `--seed` 로 지정**)

같은 `<layout>_<algo>_<variant>` = 같은 그룹 → 시드 평균 / CI 계산.

### E1. 알고리즘 비교 (직각주차, 커리큘럼 사용)
공정한 비교를 위해 모든 알고리즘을 **같은 SB3 래퍼, 같은 스텝 수(3M), 같은 커리큘럼, 같은 네트워크(256x2)**로 학습.
비교 대상: **PPO / A2C / SAC / TD3 / DDPG** x seed 1, 2, 3 = 15 run.

자동 실행 (에디터 없이 실행 파일로, 2개씩 동시에):
1. Unity 메뉴 `Parking > Build Standalone Player (직각주차 9 envs, 알고리즘 비교용)` → `Builds/ParkingTraining9/ParkingTraining.exe`
2. `python rl/run_algo_compare.py` (이미 끝난 run 은 건너뜀, 중간에 꺼도 다시 실행하면 이어서)
3. `python rl/collect_results.py --groups perp_ppo_base,perp_a2c_base,perp_sac_base,perp_td3_base,perp_ddpg_base --name E1_algo`

아래는 run 하나씩 수동으로 돌릴 때의 명령 (에디터 연결 시 `--env` 빼고 ▶ Play):

| 그룹 | 명령 (seed 1 예시) |
|---|---|
| perp_ppo_base | `python rl/train_sb3.py --algo ppo --run-id perp_ppo_base_s1 --seed 1 --steps 3000000` |
| perp_sac_base | `python rl/train_sb3.py --algo sac --run-id perp_sac_base_s1 --seed 1 --steps 3000000` |
| perp_td3_base | `python rl/train_sb3.py --algo td3 --run-id perp_td3_base_s1 --seed 1 --steps 3000000` |
| perp_ddpg_base | `python rl/train_sb3.py --algo ddpg --run-id perp_ddpg_base_s1 --seed 1 --steps 3000000` |
| perp_a2c_base | `python rl/train_sb3.py --algo a2c --run-id perp_a2c_base_s1 --seed 1 --steps 3000000` |

ML-Agents PPO (레퍼런스): `mlagents-learn config/car_parking.yaml --run-id perp_mlppo_base_s1 --seed 1`
→ SB3 PPO 와 구현이 다르므로 표에서 따로 표시.

E1 추가: PPO·A2C는 3M에서 최고 난이도에 도달하지 못해 10M으로 다시 학습함 (`perp_ppo_long`, `perp_a2c_long`, 시드 3개).

### E2. 과제 비교 (ML-Agents PPO 10M, 과제별 시드 1개)
`parking_06` (직각), `parallel_01` (평행), `revani_ppo_wait_s1` (직각 + 후진 전용 + 동물, 대기형 보상).

### E3. 동물 대응 보상 설계 비교 (직각 + 후진 전용 + 동물, ML-Agents PPO, 시드 1개)
| run | 설계 |
|---|---|
| reverse_animals_01 | 회피형 10M: 동물과 닿으면 항상 −2, 종료 |
| reverse_animals_02 | 회피형 + 이어서 학습 10M (난이도 1.0 고정, 총 20M) |
| revani_ppo_wait_s1 | 대기형 10M: 0.15 m/s 이상으로 다가가 부딪친 경우만 −2, 동물 앞에서 멈춘 동안 시간 패널티 면제 |

### E4. 하이퍼파라미터 비교 (직각 주차, SB3, 시드 3개)
| 그룹 | 바꾸는 값 | 스텝 |
|---|---|---|
| perp_td3_lr1e4 / perp_td3_base / perp_td3_lr1e3 | TD3 learning_rate 1e-4 / 3e-4 / 1e-3 | 3M |
| perp_ppo_clip01 / perp_ppo_long / perp_ppo_clip03 | PPO clip_range 0.1 / 0.2 / 0.3 | 10M |

실행 예: `python rl/run_algo_compare.py --algos td3 --variant lr1e4 --extra "--set learning_rate=1e-4"`

### 시드
모든 그룹 **seed 1, 2, 3** (시간이 되면 4, 5 추가). 시드는 PyTorch 가중치 초기화, 탐색 노이즈,
Unity `Random` (스폰 위치, 주차된 차 배치, 동물) 에 모두 적용된다.

## 6. 결과 정리 방법
```powershell
.\venv\Scripts\Activate.ps1
python rl/collect_results.py                                  # 전체 (layout 별 그래프)
python rl/collect_results.py --groups perp_ppo_base,perp_sac_base,perp_td3_base,perp_ddpg_base,perp_a2c_base --name E1_algo
python rl/collect_results.py --groups perp_td3_lr1e4,perp_td3_base,perp_td3_lr1e3 --name HP_td3_lr        # E4
python rl/collect_results.py --groups perp_ppo_clip01,perp_ppo_long,perp_ppo_clip03 --name HP_ppo_clip    # E4
python rl/report_figures.py                                   # E1 10M, E2, E3 보고서 그래프
```
출력: `analysis/summary.csv` (run 별), `analysis/group_summary.csv` (그룹 평균/표준편차/CI),
`analysis/results_table.md` (보고서 표), `analysis/fig_<name>_<metric>.png` (학습 곡선 + CI).

새 run 이 이름 규칙에 안 맞으면 `experiments/registry.csv` 에 한 줄 추가.

## 7. 지금까지의 결과 (예비, 시드 1개)

`experiments/registry.csv` 기준. **시드를 지정하지 않은 단일 run 이라 신뢰구간 없음** → 보고서에는 위 계획대로 시드 3개 재실험 결과를 쓸 것.

| Run | Layout | Success | Collision | Timeout | Animal hit | Reward | Full difficulty 도달 |
|---|---|---|---|---|---|---|---|
| parking_06 | 직각 | 0.979 | 0.009 | 0.012 | - | 4.16 | 1.96M |
| parallel_01 (9.5M 시점) | 평행 | 0.867 | 0.126 | 0.007 | - | 3.54 | 3.64M |
| reverse_animals_01 | 후진+동물 | 0.600 | 0.126 | 0.210 | 0.064 | 2.10 | 5.12M |
| reverse_animals_02 (01 이어서) | 후진+동물 | 0.911 | 0.037 | 0.008 | 0.044 | 3.70 | (고정 1.0) |

### 주의할 점 (보고서에 명시)
- 위 값은 **학습 중 지표** (ML-Agents PPO 는 확률적 정책으로 행동) — 결정적 정책 평가와 다를 수 있음
- parking_01~05 는 환경/보상을 고치던 예비 실험이라 제외
- parallel_01 은 637k 스텝에서 Unity 연결이 끊겨 `--resume` 으로 이어서 학습
