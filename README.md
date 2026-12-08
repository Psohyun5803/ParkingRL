# ParkingRL — Unity 시뮬레이터 기반 강화학습 자율주차

Unity(ML-Agents)로 만든 주차장 시뮬레이터에서 차량 에이전트가 스스로 주차하는 법을 강화학습으로 배운다.
연속 제어(가속·조향) 주차 과제에서 **5가지 강화학습 알고리즘(PPO, A2C, SAC, TD3, DDPG)** 을 비교하고,
**과제 종류**(직각·평행·후진+동물), **보상 설계**, **하이퍼파라미터**가 학습에 미치는 영향을 실험했다.

| 직각 주차 | 평행 주차 | 직각 + 후진 전용 + 동물 |
|---|---|---|
| 칸 7개, 앞·뒤 어느 방향으로 넣어도 성공 | 칸 5개, 연석을 따라 앞뒤 차 사이에 주차 | 직각 주차 맵 + 후진 주차만 인정 + 돌아다니는 강아지·고양이 |

**보고서(pptx):** [ParkingRL_presentation.pptx](https://github.com/Psohyun5803/ParkingRL/releases/download/v1.0/ParkingRL_presentation.pptx) (89 MB, 시연 영상 포함 · [Release v1.0](https://github.com/Psohyun5803/ParkingRL/releases/tag/v1.0)에 첨부)
google drive link : https://drive.google.com/drive/folders/10MmZ2KgkyJuYZgEOkvMVOqjnLwa4-rPV?usp=sharing

---

## 1. 실험 진행 내용

### 1.1 환경 (MDP)

**State (관측)**
- 벡터 6차원: 목표 칸까지 상대 위치 (x, z), 목표 칸과의 방향 차이 (sin, cos), 속도, 조향각
- 레이 센서 (RayPerceptionSensor3D, 360°, 길이 8 m)
  - 직각·평행: 광선 17개, 장애물까지 거리
  - 동물 과제: 광선 25개, `Animal` 태그 구분, 2프레임 스택 (움직임 방향 파악)

**Action (연속 2차원, [-1, 1])**
- `throttle` (+ 전진 / − 후진), `steer` (+ 오른쪽 / − 왼쪽)
- 0.1초(물리 0.02초 × 5스텝)마다 행동 결정

**Reward**

| 항목 | 값 |
|---|---|
| 주차 성공 | +2 × 정밀도(0.5~1.0), 종료 |
| 충돌(벽·주차된 차) / 추락 | −1, 종료 |
| 동물 충돌 | −2, 종료 (보상 설계에 따라 조건이 다름, 1.5절 참고) |
| 시간 패널티 | 매 스텝 −1/MaxStep (끝까지 가면 합계 −1) |
| 거리·정렬 shaping | Φ = −0.2·거리 + 0.5·w·(1 − 각도오차/90°), 매 스텝 ΔΦ |
| 선 밟기 | 칸 안에서 선을 밟고 있으면 초당 −0.1 |

**커리큘럼:** 난이도 0 → 0.25 → 0.5 → 0.75 → 1.0. 최근 200 에피소드 평균 보상이 1.5를 넘으면 다음 단계로 올라간다.

| 난이도 | 시작 위치 | 성공 조건 (거리 / 각도 / 선 / 정지 속도) |
|---|---|---|
| 0 | 목표 칸 바로 앞, ±15° | 0.8 m / 30° / 30 cm 넘어도 허용 / 0.8 m/s |
| 1.0 (최종) | 주차장 아무 곳, 아무 방향 | 0.35 m / 5° / 선 안쪽 / 0.3 m/s |

중간 난이도의 성공 조건은 두 값 사이를 선형 보간한다. 예를 들어 난이도 0.5이면 거리 0.575 m, 각도 17.5°이다.

#### 보상·성공 판정 세부 ([CarAgent.cs](Assets/src/car_agent/CarAgent.cs))

**판정에 쓰는 측정값**

| 측정값 | 정의 |
|---|---|
| 거리 | 차 중심과 목표 칸 중심 사이의 수평 거리 (m) |
| 각도 오차 | 차 진행 방향과 칸 방향 사이의 각도 (°). 직각·평행 주차는 앞·뒤 어느 쪽으로 넣어도 되므로 0~90°이다. 후진 전용 과제는 차 앞이 칸 입구를 향해야 하므로 0~180°이다. |
| 선 여유 | 차 네 모서리 중 칸 경계선(안쪽 가장자리)에 가장 가까운 모서리까지의 거리 (m). 양수는 차 전체가 선 안쪽에 있다는 뜻이고, 음수는 선을 밟았거나 칸 밖으로 나갔다는 뜻이다. |
| 속도 | 차의 현재 속력 (m/s) |

**주차 성공:** 다음 네 조건을 한 시점에 모두 만족하면 성공으로 보고 에피소드를 끝낸다.
- 거리 < 허용 거리
- 각도 오차 < 허용 각도
- 선 여유 ≥ 허용 선 여유
- |속도| < 허용 속도

허용값은 위 커리큘럼 표대로 난이도에 따라 달라진다.

**정밀도 (성공 보상 배율)**
- 성공 조건만 겨우 넘기는 것보다 칸과 나란하게 세우도록 유도하는 값이다.
- 정밀도 = 1 − 0.5 × (각도 오차 / 허용 각도)
- 각도 오차가 0°이면 1.0이고, 허용 각도에 가까울수록 0.5에 가까워진다. 성공 보상은 +2 × 정밀도이므로 +1.0~+2.0 사이가 된다.
- 예: 최종 난이도(허용 5°)에서 2°로 주차하면 정밀도 0.8, 성공 보상은 +1.6이다.
- 거리는 정밀도에 들어가지 않는다. 거리는 성공 조건과 아래 shaping으로만 반영된다.

**거리·정렬 shaping (potential 기반)**
- Φ = −0.2 × 거리 + 0.5 × w × (1 − 각도 오차 / 90°), w = clamp(1 − 거리 / 3 m, 0, 1)
- 매 스텝 ΔΦ = Φ(지금) − Φ(직전)를 보상으로 준다. 가까워지거나 더 나란해지면 +, 멀어지면 −이다.
- 정렬 항은 칸 3 m 안에서만 켜진다(w). 멀리서부터 각도를 맞추느라 접근을 미루지 않게 하려는 것이다.
- potential 차이로 주므로 에피소드 전체 합은 출발점과 도착점의 Φ 차이로 정해진다. 제자리를 맴돌며 보상을 모을 수 없다.

**그 밖의 항목**
- **시간 패널티**
  - 물리 스텝(0.02초)마다 −1/MaxStep을 준다.
  - MaxStep은 직각 주차 3000스텝(60초), 평행·동물 과제 4000스텝(80초)이다.
  - MaxStep까지 주차하지 못하면 패널티 합계가 −1이 되고 에피소드가 끝난다(타임아웃).
  - 대기형 보상에서는 동물 때문에 멈춰 있는 동안 이 패널티를 면제한다.
- **선 밟기:** 차 중심이 목표 칸 안에 있고 선 여유가 허용값보다 작으면 초당 −0.1을 준다.
  - 칸에 들어갈 때 앞 선을 지나는 순간은 차 중심이 아직 칸 밖이므로 벌점이 없다.
  - 선을 밟은 채 버티는 행동만 막는다.
- **충돌:** 벽이나 주차된 차와 부딪히면 −1을 주고 에피소드를 끝낸다. 바닥 접촉은 충돌로 보지 않는다. 맵 밖으로 떨어지면 그 스텝의 보상을 −1로 덮어쓰고 에피소드를 끝낸다.

자세한 정의는 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) 참고.

State 크기: 직각·평행 주차 6 + 34 = **40차원**, 동물 과제 6 + 150 = **156차원** (광선 25개 × (태그 1 + 2) × 2프레임).

### 1.2 실험 설정과 평가 지표

- 한 씬에 주차장 9개를 복제해 동시에 학습 (병렬 환경 9개), 20배속
- **주 지표:** 주차 성공률. 최종 성능 = 학습 마지막 1M 스텝의 평균 (최고 난이도 구간)
- **보조 지표:** 충돌률, 타임아웃률, 동물 충돌률, 에피소드 길이, 최고 난이도 도달 스텝(데이터 효율), 학습 시간
- **신뢰도:** 같은 설정을 시드 1, 2, 3으로 반복하고 평균 ± 95% 신뢰구간 (t 분포, n = 3 → t = 4.303)
- 실험 환경: AMD Ryzen 7 2700, 32 GB RAM, PyTorch CPU, Windows 10

### 1.3 E1. 알고리즘 비교 (직각 주차, SB3, 시드 3개)

모든 알고리즘에 같은 네트워크(256×256), 학습률 3e-4, γ 0.99, 같은 커리큘럼을 사용했다.

| 알고리즘 | 스텝 | 성공률 | 충돌률 | 최고 난이도 도달 | 학습 시간 |
|---|---|---|---|---|---|
| **SAC** | 3M | **0.998 ± 0.000** | 0.001 ± 0.000 | 0.65M | 7.2 h |
| **TD3** | 3M | **0.997 ± 0.002** | 0.002 ± 0.002 | **0.41M** | 4.7 h |
| DDPG | 3M | 0.767 ± 0.447 | 0.080 ± 0.153 | 0.65M | 4.3 h |
| PPO | 3M | 0.572 ± 0.093 | 0.223 ± 0.024 | 도달 못 함 | 0.6 h |
| A2C | 3M | 0.307 ± 0.037 | 0.440 ± 0.048 | 도달 못 함 | 0.7 h |
| PPO | 10M | 0.982 ± 0.012 | 0.005 ± 0.005 | 4.21M | 2.1 h |
| A2C | 10M | 0.412 ± 0.064 | 0.309 ± 0.065 | 시드 1개만 (9.46M) | 2.1 h |

- 같은 3M 스텝에서는 off-policy 알고리즘인 SAC·TD3가 가장 좋았다. TD3는 PPO보다 약 10배 적은 데이터로 최고 난이도에 도달했다.
- DDPG는 세 시드 모두 성공률 0.99 이상까지 갔다가, 그중 두 시드가 학습 후반에 무너졌다. TD3의 개선 기법(쌍둥이 critic, 정책 업데이트 지연)이 이를 막았다.
- PPO·A2C는 3M에서 최고 난이도에 도달하지 못해 10M으로 추가 실험했다. PPO는 0.982까지 올랐지만 A2C는 0.412에 그쳤다.
- 학습 시간 기준으로는 PPO가 가장 빠르다. off-policy 알고리즘은 매 스텝 경사 업데이트를 2번씩 하기 때문이다.

그래프: [fig_E1_algo_success.png](analysis/fig_E1_algo_success.png) · [fig_E1_long_ppo_a2c.png](analysis/fig_E1_long_ppo_a2c.png) · [fig_E1_long_success.png](analysis/fig_E1_long_success.png)

### 1.4 E2. 과제 비교 (ML-Agents PPO 10M, 과제별 시드 1개)

| 과제 | 성공률 | 충돌률 | 동물 충돌 | 최고 난이도 도달 |
|---|---|---|---|---|
| 직각 주차 | 0.979 | 0.009 | – | 1.96M |
| 직각 + 후진 전용 + 동물 (대기형 보상) | 0.929 | 0.021 | 0.047 | 2.82M |
| 평행 주차 | 0.879 | 0.115 | – | 3.64M |

- 평행 주차가 가장 어려웠고, 실패 대부분이 충돌이었다. 앞뒤 차 사이 좁은 공간에 들어가야 하기 때문이다.
- 동물 과제는 직각 주차 맵에 "후진 전용"과 "동물" 두 조건을 더한 것이라, 각 조건의 영향은 분리하지 못했다.

그래프: [fig_E2_tasks.png](analysis/fig_E2_tasks.png)

### 1.5 E3. 동물 대응 보상 설계 비교 (직각 + 후진 전용 + 동물, ML-Agents PPO, 시드 1개)

| 설계 | 내용 |
|---|---|
| 회피형 | 동물과 닿으면 항상 −2, 종료. 정지해 있어도 시간 패널티 부과 |
| 대기형 | 차가 0.15 m/s 이상으로 다가가 부딪친 경우에만 −2, 종료. 진행 방향 2.5 m 안에 동물이 있어 정지한 동안은 시간 패널티 면제 |

| 설계 | 학습 스텝 | 성공률 | 타임아웃 | 동물 충돌 | 최고 난이도 도달 |
|---|---|---|---|---|---|
| 회피형 | 10M | 0.600 | 0.210 | 0.064 | 5.12M |
| 회피형 + 이어서 학습 | 20M | 0.911 | 0.008 | 0.044 | (1.0 고정) |
| **대기형** | **10M** | **0.929** | **0.003** | 0.047 | **2.82M** |

- 대기형은 절반의 학습량으로 회피형(20M)보다 높은 성공률을 냈다. 개선은 주로 타임아웃 감소에서 나왔다.
- 대기형에서는 쉬운 단계(L0)의 동물 움직임도 함께 바뀌어, 순수한 보상 효과만 비교한 것은 아니다.

그래프: [fig_E3_reward.png](analysis/fig_E3_reward.png)

### 1.6 E4. 하이퍼파라미터 비교 (직각 주차, SB3, 시드 3개)

E1의 결과가 기본 하이퍼파라미터 선택에 좌우되지 않는지 확인하기 위해, 두 가지를 각각 3가지 값으로 바꿔 실험했다. 나머지 설정은 E1과 같다.
- 3M 스텝에서 가장 데이터 효율이 좋았던 TD3: 학습률
- on-policy 대표인 PPO: clip 범위

| TD3 학습률 (3M) | 성공률 | 충돌률 | 최고 난이도 도달 |
|---|---|---|---|
| 1e-4 | 0.997 ± 0.000 | 0.002 ± 0.001 | 0.71M |
| **3e-4 (기본)** | 0.997 ± 0.002 | 0.002 ± 0.002 | 0.41M |
| 1e-3 | 0.996 ± 0.001 | 0.003 ± 0.001 | **0.36M** |

| PPO clip (10M) | 성공률 | 충돌률 | 최고 난이도 도달 |
|---|---|---|---|
| 0.1 | 0.956 ± 0.049 | 0.019 ± 0.015 | 5.32M |
| **0.2 (기본)** | **0.982 ± 0.012** | 0.005 ± 0.005 | **4.21M** |
| 0.3 | 0.976 ± 0.022 | 0.007 ± 0.011 | 4.68M |

- TD3는 학습률을 10배 범위에서 바꿔도 최종 성공률이 약 0.997로 같았다. 차이는 학습 속도에서만 났다. 1e-4는 최고 난이도 도달에 기본값보다 약 1.7배 많은 데이터가 필요했다.
- PPO는 기본값 0.2가 가장 좋았지만, 0.3과의 차이는 신뢰구간 안이다. clip 0.1은 정책 업데이트 폭이 좁아 학습이 가장 느렸고 시드 간 편차도 가장 컸다.
- 두 알고리즘 모두 기본값이 이미 적절했다. 따라서 E1의 알고리즘 간 차이는 하이퍼파라미터 선택 때문이 아니라고 볼 수 있다.

그래프: [fig_HP_td3_lr_success.png](analysis/fig_HP_td3_lr_success.png) · [fig_HP_ppo_clip_success.png](analysis/fig_HP_ppo_clip_success.png)

전체 결과표: [analysis/results_table.md](analysis/results_table.md)

### 1.7 학습된 모델 다운로드

모든 실험의 최종 모델(신경망 가중치)이 저장소에 들어 있다. 신경망 구조는 모두 같다: MLP 은닉층 256 × 256, 입력은 State(40 / 156차원), 출력은 Action 2차원.

- **한 번에 받기:** [저장소 ZIP 다운로드](https://github.com/Psohyun5803/ParkingRL/archive/refs/heads/main.zip) 또는 `git clone`
- **개별 파일:** 아래 링크를 연 뒤 GitHub 화면 오른쪽 위의 다운로드 버튼(↓)을 누른다.

**E1. SB3 모델 (.zip, 직각 주차, 21개)**
- 경로: `results_sb3/perp_<알고리즘>_<설정>_s<시드>/final_model.zip`
- 불러오기: `TD3.load(경로)` 형태로 Python에서 바로 불러올 수 있다 (2.0절 C, 2.6절).

| 알고리즘 | 3M 스텝 (시드 1 / 2 / 3) | 10M 스텝 (시드 1 / 2 / 3) |
|---|---|---|
| SAC | [s1](results_sb3/perp_sac_base_s1/final_model.zip) · [s2](results_sb3/perp_sac_base_s2/final_model.zip) · [s3](results_sb3/perp_sac_base_s3/final_model.zip) | – |
| TD3 | [s1](results_sb3/perp_td3_base_s1/final_model.zip) · [s2](results_sb3/perp_td3_base_s2/final_model.zip) · [s3](results_sb3/perp_td3_base_s3/final_model.zip) | – |
| DDPG | [s1](results_sb3/perp_ddpg_base_s1/final_model.zip) · [s2](results_sb3/perp_ddpg_base_s2/final_model.zip) · [s3](results_sb3/perp_ddpg_base_s3/final_model.zip) | – |
| PPO | [s1](results_sb3/perp_ppo_base_s1/final_model.zip) · [s2](results_sb3/perp_ppo_base_s2/final_model.zip) · [s3](results_sb3/perp_ppo_base_s3/final_model.zip) | [s1](results_sb3/perp_ppo_long_s1/final_model.zip) · [s2](results_sb3/perp_ppo_long_s2/final_model.zip) · [s3](results_sb3/perp_ppo_long_s3/final_model.zip) |
| A2C | [s1](results_sb3/perp_a2c_base_s1/final_model.zip) · [s2](results_sb3/perp_a2c_base_s2/final_model.zip) · [s3](results_sb3/perp_a2c_base_s3/final_model.zip) | [s1](results_sb3/perp_a2c_long_s1/final_model.zip) · [s2](results_sb3/perp_a2c_long_s2/final_model.zip) · [s3](results_sb3/perp_a2c_long_s3/final_model.zip) |

E4 하이퍼파라미터 비교 모델 12개도 같은 규칙의 경로에 있다.
- TD3: `perp_td3_lr1e4_s*`, `perp_td3_lr1e3_s*`
- PPO: `perp_ppo_clip01_s*`, `perp_ppo_clip03_s*`

**E2·E3. ML-Agents PPO 모델 (.onnx, 5개)**
- ONNX 표준 형식이라 `onnxruntime` 등으로 열어 구조와 가중치를 확인할 수 있다.
  - 예: `pip install onnxruntime` 후 `python -c "import onnxruntime as o; print([(i.name, i.shape) for i in o.InferenceSession('Assets/src/car_agent/Models/PPO/CarParking_ppo_parallel.onnx').get_inputs()])"`
  - 출력: `[('obs_0', ['batch', 34]), ('obs_1', ['batch', 6])]`. 레이 34차원과 벡터 6차원이다. 동물 과제 모델은 레이가 150차원이다.
- 시연은 Unity에서 한다 (2.6절).

| 모델 | 실험 | 성공률 |
|---|---|---|
| [CarParking_ppo_backparking .onnx](<Assets/src/car_agent/Models/PPO/CarParking_ppo_backparking .onnx>) | E2 직각 주차 (parking_06) | 0.979 |
| [CarParking_ppo_parallel.onnx](Assets/src/car_agent/Models/PPO/CarParking_ppo_parallel.onnx) | E2 평행 주차 (parallel_01) | 0.879 |
| [CarParking_ppo_animal_ver2.onnx](Assets/src/car_agent/Models/PPO/CarParking_ppo_animal_ver2.onnx) | E2·E3 동물 과제, 대기형 10M (revani_ppo_wait_s1) | 0.929 |
| [CarParking_ppo_animal_avoid10M.onnx](Assets/src/car_agent/Models/PPO/CarParking_ppo_animal_avoid10M.onnx) | E3 회피형 10M (reverse_animals_01) | 0.600 |
| [CarParking_ppo_animal.onnx](Assets/src/car_agent/Models/PPO/CarParking_ppo_animal.onnx) | E3 회피형 + 이어서 학습 20M (reverse_animals_02) | 0.911 |

---

## 2. 실행 방법

### 2.0 Unity 없이 확인하기

Unity를 설치하지 않은 PC에서도 아래 세 가지로 결과를 확인할 수 있다. B의 실행 파일은 Unity 실행에 필요한 부분이 모두 들어 있는 독립 실행 파일이라 Unity 설치가 필요 없다.

| 방법 | 하는 일 | 모델 실행 | 필요한 것 |
|---|---|---|---|
| A. 결과표·그래프 다시 만들기 | 저장소의 학습 기록(TensorBoard 로그)으로 보고서의 수치와 그래프를 다시 만든다 | ✗ | Python (버전·OS 무관) |
| B. 학습된 모델 시연 | 직각 주차 환경에서 학습된 SB3 모델이 실제로 차를 운전한다 | ✓ | Windows + Python 3.10 |
| C. 모델 파일 확인 | 모델 파일을 불러와 입력·출력 크기와 학습 스텝 수를 확인한다 | ✗ | Python |

아래 명령은 Windows PowerShell 기준이다. 가상환경을 `activate` 하지 않고 `.\venv_*\Scripts\python.exe` 로 직접 실행하므로, PowerShell 실행 정책 때문에 `activate` 가 막혀도 그대로 따라 할 수 있다. macOS·Linux에서는 `.\venv_a\Scripts\python.exe` 대신 `venv_a/bin/python` 을 쓴다.

**0. 저장소 받기**

```powershell
git clone https://github.com/Psohyun5803/ParkingRL.git
cd ParkingRL
```

git이 없으면 [ZIP 다운로드](https://github.com/Psohyun5803/ParkingRL/archive/refs/heads/main.zip) 후 압축을 풀고 그 폴더에서 진행한다. 이 경우 A의 마지막 `git status` 확인은 할 수 없다.

**A. 결과표·그래프 다시 만들기**

학습을 다시 하지 않고, 저장된 학습 기록만 읽어서 표와 그래프를 다시 만든다.

```powershell
python -m venv venv_a
.\venv_a\Scripts\python.exe -m pip install -r requirements-analysis.txt      # numpy, matplotlib, tensorboard
.\venv_a\Scripts\python.exe rl/collect_results.py
.\venv_a\Scripts\python.exe rl/collect_results.py --groups perp_ppo_base,perp_a2c_base,perp_sac_base,perp_td3_base,perp_ddpg_base --name E1_algo
.\venv_a\Scripts\python.exe rl/collect_results.py --groups perp_td3_lr1e4,perp_td3_base,perp_td3_lr1e3 --name HP_td3_lr
.\venv_a\Scripts\python.exe rl/collect_results.py --groups perp_ppo_clip01,perp_ppo_long,perp_ppo_clip03 --name HP_ppo_clip
.\venv_a\Scripts\python.exe rl/report_figures.py
git status --short -- analysis/*.md analysis/*.csv
```

- 결과는 `analysis/` 에 덮어쓴다.
- **정상:** 마지막 `git status` 가 아무것도 출력하지 않으면, 다시 만든 결과표가 저장소의 결과표(1장의 수치)와 완전히 같다는 뜻이다.
- 그래프 PNG는 matplotlib 버전에 따라 바이트가 달라져 "변경됨"으로 표시될 수 있지만, 내용은 같다.

**B. 학습된 모델 시연 (Windows)**

1) [Release v1.0](https://github.com/Psohyun5803/ParkingRL/releases/tag/v1.0) 에서 실행 파일을 받아 압축을 푼다. 직각 주차 환경 9개가 들어 있다.

```powershell
Invoke-WebRequest https://github.com/Psohyun5803/ParkingRL/releases/download/v1.0/ParkingTraining9.zip -OutFile ParkingTraining9.zip
Expand-Archive ParkingTraining9.zip -DestinationPath Builds\ParkingTraining9
Test-Path Builds\ParkingTraining9\ParkingTraining.exe       # True 가 나와야 한다
```

2) Python 3.10 가상환경을 만들고 패키지를 설치한다. PyTorch가 포함되어 5~10분 걸린다. `mlagents` 패키지가 Python 3.10에서만 설치되므로 버전을 맞춰야 한다.

```powershell
py -3.10 -m venv venv_b
.\venv_b\Scripts\python.exe -m pip install -r requirements.txt
```

3) 모델을 실행한다.

```powershell
.\venv_b\Scripts\python.exe rl/train_sb3.py --play results_sb3/perp_td3_base_s1/final_model.zip --env Builds/ParkingTraining9/ParkingTraining.exe --time-scale 1
```

- **정상:** 창이 열리고 차 9대가 동시에 주차한다. 터미널에는 에피소드마다 보상과 길이가 출력되며, 주차에 성공하면 보상이 약 4이다.
- **명령 한 번에 모델 하나만 실행된다.** 여러 모델이 차례로 실행되지 않는다.
  - 창 하나에 주차장 9개가 있고, 같은 모델이 차 9대를 동시에 운전한다.
  - 에피소드가 끝나면 자동으로 새로 시작하므로, Ctrl + C를 누를 때까지 계속 실행된다. Ctrl + C를 누르면 실행 파일 창도 함께 닫힌다.
- **다른 모델을 보려면** Ctrl + C로 종료한 뒤, `--play` 뒤의 폴더 이름만 바꿔 같은 명령을 다시 실행한다.

| 모델 | `--play` 경로 |
|---|---|
| SAC | `results_sb3/perp_sac_base_s1/final_model.zip` |
| TD3 | `results_sb3/perp_td3_base_s1/final_model.zip` |
| DDPG | `results_sb3/perp_ddpg_base_s1/final_model.zip` |
| PPO (10M) | `results_sb3/perp_ppo_long_s1/final_model.zip` |
| A2C (10M) | `results_sb3/perp_a2c_long_s1/final_model.zip` |

- 시드 2, 3 모델은 `_s1` 을 `_s2`, `_s3` 로 바꾼다.
- PPO·A2C는 3M 모델(`perp_ppo_base_s1`, `perp_a2c_base_s1`)이 최고 난이도까지 학습되지 않아, 위 표에는 10M 모델을 적었다.
- 같은 실행 파일로 짧은 학습도 해 볼 수 있다 (30만 스텝): `.\venv_b\Scripts\python.exe rl/run_algo_compare.py --algos td3 --seeds 1 --steps 300000 --variant test`
- 평행 주차·동물 과제 모델(.onnx)은 실행 파일로 빌드하지 않아 Unity 에디터에서만 시연할 수 있다 (2.6절). 이 모델들의 수치는 A로 확인할 수 있다.

**C. 모델 파일 확인 (A의 가상환경 사용)**

```powershell
.\venv_a\Scripts\python.exe -m pip install stable-baselines3
.\venv_a\Scripts\python.exe -c "from stable_baselines3 import TD3; m = TD3.load('results_sb3/perp_td3_base_s1/final_model.zip', device='cpu'); print(m.observation_space.shape, m.action_space, m.num_timesteps)"
```

- **정상:** `(40,) Box(-1.0, 1.0, (2,), float32) 3000006`
  - 관측 40차원(벡터 6 + 레이 34), 행동 2차원, 3M 스텝 학습을 뜻한다.
- 버전을 고정하지 않고 최신 SB3를 설치한다. 2.4.1은 numpy<2를 요구해서 Python 3.13 이상에서는 설치에 실패한다.
- 최신 SB3에서는 `Could not deserialize object lr_schedule` 경고가 뜬다. 학습률 스케줄 객체만 못 읽는 것이고 정책 가중치는 정상으로 불러오므로 무시해도 된다.

### 2.1 준비

- **Unity** 6000.6.7f1 (ML-Agents 4.0.0 패키지 포함, `Packages/com.unity.ml-agents`)
- **Python** 3.10

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

이후 명령은 모두 프로젝트 폴더에서, venv를 켠 상태로 실행한다.

### 2.2 학습 씬 만들기 (Unity 메뉴 `Parking`)

| 메뉴 | 결과 |
|---|---|
| `Build Training Scene (1 env)` / `(9 envs, 병렬학습)` | `Assets/Scenes/ParkingTraining.unity` (직각 주차) |
| `Build Parallel Parking Scene (1 env)` / `(9 envs, 병렬학습)` | `Assets/Scenes/ParallelParkingTraining.unity` |
| `Build Reverse Parking + Animals Scene (1 env)` / `(9 envs, 병렬학습)` | `Assets/Scenes/ReverseParkingAnimals.unity` |
| `Build Standalone Player (직각주차 9 envs, 알고리즘 비교용)` | `Builds/ParkingTraining9/ParkingTraining.exe` (SB3 실험용 실행 파일) |

학습에는 9 envs, 영상·시연에는 1 env 씬을 쓴다.

### 2.3 ML-Agents PPO 학습 (E2, E3)

```powershell
mlagents-learn config/car_parking.yaml --run-id parking_07
# 터미널에 "Start training by pressing the Play button" 이 나오면 Unity 에서 ▶ Play
```

- 이어서 학습: `--resume`
- 기존 모델에서 시작해 최고 난이도로 미세조정: `mlagents-learn config/car_parking_finetune.yaml --run-id <새 이름> --initialize-from <기존 run>`
- 결과: `results/<run-id>/` (모델 `CarParking.onnx`, TensorBoard 기록)

### 2.4 SB3 알고리즘 학습 (E1, E4)

실행 파일로 여러 실험을 동시에 자동 실행 (에디터 불필요):

```powershell
python rl/run_algo_compare.py                                        # PPO/A2C/SAC/TD3/DDPG x 시드 1,2,3, 3M 스텝
python rl/run_algo_compare.py --algos ppo a2c --steps 10000000 --variant long   # 10M 추가 실험
# E4 하이퍼파라미터 비교 (같은 방식으로 lr1e3 = 1e-3, clip03 = 0.3)
python rl/run_algo_compare.py --algos td3 --variant lr1e4 --extra "--set learning_rate=1e-4" --parallel 3
python rl/run_algo_compare.py --algos ppo --steps 10000000 --variant clip01 --extra "--set clip_range=0.1" --parallel 1 --worker-start 4
python rl/run_algo_compare.py --dry-run                              # 실행할 명령만 확인
```

- 이름 규칙: `perp_<algo>_<variant>_s<seed>` → `results_sb3/<이름>/`
- 이미 끝난 실험은 건너뛰므로, 중간에 꺼도 다시 실행하면 이어서 진행한다.
- `--parallel N`: 동시에 돌릴 개수 (기본 2) / `--extra "--set key=value"`: 하이퍼파라미터 변경

실험 하나만 직접 돌릴 때 (`--env` 를 빼면 에디터에 연결, ▶ Play):

```powershell
python rl/train_sb3.py --algo td3 --run-id perp_td3_base_s1 --seed 1 --steps 3000000
```

### 2.5 결과 정리 (표·그래프)

```powershell
python rl/collect_results.py --groups perp_ppo_base,perp_a2c_base,perp_sac_base,perp_td3_base,perp_ddpg_base --name E1_algo
```

- 출력: `analysis/summary.csv` (실행별), `analysis/group_summary.csv` (그룹 평균·신뢰구간), `analysis/results_table.md`, `analysis/fig_<name>_<지표>.png`
- 아직 학습이 끝나지 않은 SB3 실험은 자동으로 제외된다. `--exclude "<정규식>"` 으로 특정 실험을 뺄 수 있다.

학습 곡선 실시간 확인:

```powershell
tensorboard --logdir results_sb3     # ML-Agents 결과는 --logdir results
```

### 2.6 학습된 모델 실행 (시연·영상)

**SB3 모델 (.zip)** — Python이 모델을 돌려 에디터를 조종한다.

```powershell
python rl/train_sb3.py --play results_sb3/perp_td3_base_s1/final_model.zip --time-scale 1
# 60초 안에 Unity 에서 ParkingTraining.unity 를 열고 ▶ Play
```

- 최고 난이도(1.0), 탐색 없이(deterministic) 실행된다. `--difficulty 0.5` 로 난이도 변경 가능.

**ML-Agents 모델 (.onnx)** — Python 없이 Unity 안에서 실행한다.

1. 씬을 열고 에이전트의 Behavior Parameters › Behavior Type 을 `Inference Only` 로 설정
2. Model 에 `Assets/src/car_agent/Models/PPO/` 의 .onnx 를 넣고 ▶ Play

| 모델 파일 | 실험 |
|---|---|
| `CarParking_ppo_backparking .onnx` | 직각 주차 (parking_06) |
| `CarParking_ppo_parallel.onnx` | 평행 주차 (parallel_01) |
| `CarParking_ppo_animal_avoid10M.onnx` | 동물 과제, 회피형 10M (reverse_animals_01) |
| `CarParking_ppo_animal.onnx` | 동물 과제, 회피형 + 이어서 학습 (reverse_animals_02) |
| `CarParking_ppo_animal_ver2.onnx` | 동물 과제, 대기형 10M (revani_ppo_wait_s1) |

---

## 3. 파일 구조

```
ParkingRL/
├── Assets/
│   ├── src/car_agent/                  # 직접 작성한 코드
│   │   ├── CarAgent.cs                 #   에이전트: 관측, 보상, 성공/실패 판정, 커리큘럼 적용, 동물 대응
│   │   ├── Move.cs                     #   차량 운동 모델 (throttle/steer → 속도, 조향)
│   │   ├── Animal.cs                   #   돌아다니는 강아지·고양이
│   │   ├── Editor/ParkingEnvBuilder.cs #   Unity 메뉴 "Parking": 학습 씬·실행 파일 자동 생성
│   │   └── Models/PPO/*.onnx           #   학습된 ML-Agents 모델 (Unity 에서 바로 실행)
│   ├── Scenes/
│   │   ├── ParkingTraining.unity       #   직각 주차
│   │   ├── ParallelParkingTraining.unity  # 평행 주차
│   │   ├── ReverseParkingAnimals.unity #   직각 + 후진 전용 + 동물
│   │   └── Build/ParkingTraining9_Player.unity  # SB3 실험용 실행 파일을 만드는 씬
│   └── CartoonCarFree/, PolyOne/, DavidJalbert/  # 차량·동물·사람 3D 에셋
├── Packages/com.unity.ml-agents/       # ML-Agents 4.0.0 (일부 수정)
├── config/
│   ├── car_parking.yaml                # ML-Agents PPO 하이퍼파라미터 + 커리큘럼
│   └── car_parking_finetune.yaml       # 최고 난이도 고정 미세조정용
├── rl/                                 # Python 코드
│   ├── unity_vec_env.py                #   Unity 환경을 SB3 VecEnv 로 감싸는 래퍼 (9개 병렬, 커리큘럼 관리)
│   ├── train_sb3.py                    #   SB3 알고리즘 학습 / --play 로 모델 실행
│   ├── run_algo_compare.py             #   여러 알고리즘·시드 실험 자동 실행
│   ├── collect_results.py              #   TensorBoard 기록 → 표, 신뢰구간, 그래프
│   └── report_figures.py               #   보고서용 그래프 (E1 10M, E2, E3)
├── results/                            # ML-Agents 학습 결과 (모델, 설정, TensorBoard 기록)
├── results_sb3/                        # SB3 학습 결과 (final_model.zip, config.json, TensorBoard 기록)
├── analysis/                           # 결과 정리 출력
│   ├── results_table.md                #   최종 결과표 (평균 ± 95% 신뢰구간)
│   ├── summary.csv, group_summary.csv  #   실행별 / 그룹별 수치
│   ├── curves/*.csv                    #   실행별 학습 곡선 데이터
│   └── fig_*.png                       #   그래프 (E1~E4, E4는 fig_HP_*)
├── experiments/registry.csv            # 실험 목록 (이름 규칙에 안 맞는 실행의 그룹·시드 정보)
├── docs/EXPERIMENTS.md                 # 실험 환경, MDP, 지표, 하이퍼파라미터 상세
├── requirements.txt                    # Python 패키지 버전 (학습·실행용, Windows)
└── requirements-analysis.txt           # 결과표·그래프만 다시 만들 때 필요한 최소 패키지
```

- 체크포인트(`ckpt_*.zip`, `.pt`), 로그, Unity 자동 생성 폴더(`Library/`, `Temp/` 등), 빌드한 실행 파일(`Builds/`)은 저장소에 포함하지 않는다.
- `results_sb3/` 의 모델은 SB3 형식(.zip)이라 Unity 에 직접 넣을 수 없다. 2.6절의 `--play` 로 실행한다.
