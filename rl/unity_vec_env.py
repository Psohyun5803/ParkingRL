"""
Unity ML-Agents 주차 환경을 Stable-Baselines3 VecEnv 로 감싸는 래퍼.

- 씬 안의 에이전트 N 개(ParkingEnv_0..N-1) = SB3 의 병렬 환경 N 개
- 연속 행동 [throttle, steer] in [-1, 1] -> A2C / DDPG / TD3 / SAC / PPO 용
- ML-Agents 의 PPO 학습과 같은 커리큘럼("difficulty" 0 -> 1)을 Python 쪽에서 직접 관리
- Unity 의 StatsRecorder 값(Parking/SuccessRate 등)을 받아서 TensorBoard 에 기록할 수 있게 노출

주의: ML-Agents 는 에피소드마다 agent_id 가 바뀔 수 있어서, id -> 슬롯(환경 index)을 동적으로 매핑한다.
"""
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

class Curriculum:
    """config/car_parking.yaml 의 커리큘럼과 같은 규칙: 최근 평균 보상 > threshold 면 다음 단계"""

    def __init__(self, values=(0.0, 0.25, 0.5, 0.75, 1.0), threshold=1.5, min_lesson_length=200, window=200):
        self.values = list(values)
        self.threshold = threshold
        self.min_lesson_length = min_lesson_length
        self.returns = deque(maxlen=window)
        self.lesson = 0
        self.episodes_in_lesson = 0

    @property
    def value(self) -> float:
        return self.values[self.lesson]

    def add_episode(self, ep_return: float) -> bool:
        """에피소드 결과 추가. 단계가 올라가면 True"""
        self.returns.append(ep_return)
        self.episodes_in_lesson += 1
        if (
            self.lesson < len(self.values) - 1
            and self.episodes_in_lesson >= self.min_lesson_length
            and np.mean(self.returns) > self.threshold
        ):
            self.lesson += 1
            self.episodes_in_lesson = 0
            self.returns.clear()
            return True
        return False


class UnityParkingVecEnv(VecEnv):
    def __init__(
        self,
        file_name: Optional[str] = None,   # None = 에디터에서 Play 눌러 연결
        time_scale: float = 20.0,
        curriculum: Optional[Curriculum] = None,
        fixed_difficulty: Optional[float] = None,
        no_graphics: bool = False,
        worker_id: int = 0,
        seed: int = 0,
        timeout_wait: int = 120,
    ):
        self.curriculum = curriculum
        self.fixed_difficulty = fixed_difficulty

        self._engine = EngineConfigurationChannel()
        self._params = EnvironmentParametersChannel()
        self._stats = StatsSideChannel()

        if file_name is None:
            print(">>> Unity 에디터에서 ▶ Play 를 눌러주세요 (최대 %d초 대기)..." % timeout_wait)
        self.env = UnityEnvironment(
            file_name=file_name,
            worker_id=worker_id,
            seed=seed,
            no_graphics=no_graphics,
            side_channels=[self._engine, self._params, self._stats],
            timeout_wait=timeout_wait,
        )
        self._engine.set_configuration_parameters(time_scale=time_scale)
        self._apply_difficulty()
        self.env.reset()

        self.behavior = list(self.env.behavior_specs.keys())[0]
        spec = self.env.behavior_specs[self.behavior]
        assert spec.action_spec.continuous_size == 2, "Behavior 의 연속 행동이 2개여야 함"
        self.obs_size = int(sum(np.prod(o.shape) for o in spec.observation_specs))

        ds = self._wait_for_decisions()
        n = len(ds)
        print(f">>> 연결됨: behavior={self.behavior}, 에이전트 {n}개, 관측 크기 {self.obs_size}, "
              "행동=연속 2개")

        obs_space = spaces.Box(-np.inf, np.inf, shape=(self.obs_size,), dtype=np.float32)
        act_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        super().__init__(n, obs_space, act_space)

        self._slot_of: Dict[int, int] = {}
        self._id_of: List[Optional[int]] = [None] * n
        self._obs = np.zeros((n, self.obs_size), dtype=np.float32)
        self._ep_ret = np.zeros(n, dtype=np.float64)
        self._ep_len = np.zeros(n, dtype=np.int64)
        self._last_ds_ids: List[int] = []
        self._actions: Optional[np.ndarray] = None
        self._fresh = True
        self._assign_decisions(ds, freed=list(range(n)), rewards=None)

    # ------------------------------------------------------------------ 내부
    def _apply_difficulty(self):
        if self.fixed_difficulty is not None:
            self._params.set_float_parameter("difficulty", float(self.fixed_difficulty))
        elif self.curriculum is not None:
            self._params.set_float_parameter("difficulty", float(self.curriculum.value))

    def _wait_for_decisions(self):
        for _ in range(1000):
            ds, _ = self.env.get_steps(self.behavior)
            if len(ds) > 0:
                return ds
            self.env.step()
        raise RuntimeError("에이전트가 결정을 요청하지 않음 (Behavior Type 이 Default 인지 확인)")

    @staticmethod
    def _flat(obs_list, j) -> np.ndarray:
        return np.concatenate([o[j].reshape(-1) for o in obs_list]).astype(np.float32)

    def _assign_decisions(self, ds, freed: List[int], rewards: Optional[np.ndarray]):
        for j, aid in enumerate(ds.agent_id):
            aid = int(aid)
            if aid in self._slot_of:
                slot = self._slot_of[aid]
                r = float(ds.reward[j])
                if rewards is not None:
                    rewards[slot] += r
                self._ep_ret[slot] += r
            else:
                # 새 에피소드를 시작한 에이전트 -> 빈 슬롯에 배정
                slot = freed.pop(0) if freed else self._id_of.index(None)
                self._slot_of[aid] = slot
                self._id_of[slot] = aid
                self._ep_ret[slot] = float(ds.reward[j])  # 새 에피소드 첫 구간 보상
                self._ep_len[slot] = 0
            self._obs[slot] = self._flat(ds.obs, j)
        self._last_ds_ids = [int(a) for a in ds.agent_id]

    # ------------------------------------------------------------------ VecEnv API
    def reset(self):
        if self._fresh:
            self._fresh = False
            return self._obs.copy()
        self._apply_difficulty()
        self.env.reset()
        self._slot_of.clear()
        self._id_of = [None] * self.num_envs
        ds = self._wait_for_decisions()
        self._assign_decisions(ds, freed=list(range(self.num_envs)), rewards=None)
        return self._obs.copy()

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = actions

    def step_wait(self):
        n = self.num_envs
        cont = np.clip(np.asarray(self._actions, dtype=np.float32).reshape(n, 2), -1.0, 1.0)

        ordered = np.stack([cont[self._slot_of[a]] for a in self._last_ds_ids]).astype(np.float32)
        self.env.set_actions(self.behavior, ActionTuple(continuous=ordered))

        rewards = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=bool)
        infos: List[Dict[str, Any]] = [{} for _ in range(n)]
        freed: List[int] = []
        lesson_changed = False

        while True:
            self.env.step()
            ds, ts = self.env.get_steps(self.behavior)

            # 1) 끝난 에이전트 처리
            for j, aid in enumerate(ts.agent_id):
                slot = self._slot_of.pop(int(aid), None)
                if slot is None:
                    continue
                r = float(ts.reward[j])
                rewards[slot] += r
                self._ep_ret[slot] += r
                dones[slot] = True
                infos[slot]["terminal_observation"] = self._flat(ts.obs, j)
                infos[slot]["TimeLimit.truncated"] = bool(ts.interrupted[j])
                infos[slot]["episode"] = {"r": float(self._ep_ret[slot]), "l": int(self._ep_len[slot] + 1)}
                if self.curriculum is not None and self.fixed_difficulty is None:
                    lesson_changed |= self.curriculum.add_episode(float(self._ep_ret[slot]))
                self._id_of[slot] = None
                freed.append(slot)

            # 2) 결정 요청한 에이전트 처리 (DecisionRequester 로 전원이 같은 스텝에 요청)
            if len(ds) > 0:
                self._assign_decisions(ds, freed, rewards)
                if len(ds) == n and all(i is not None for i in self._id_of):
                    break

        self._ep_len[~dones] += 1
        if lesson_changed:
            self._apply_difficulty()
            print(f">>> 커리큘럼 단계 상승: lesson {self.curriculum.lesson}, difficulty={self.curriculum.value}")
        return self._obs.copy(), rewards, dones, infos

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        return [getattr(self, attr_name, None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> List[Any]:
        return [None for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None) -> List[bool]:
        return [False for _ in self._get_indices(indices)]

    # ------------------------------------------------------------------ 기록용
    def pop_unity_stats(self) -> Dict[str, float]:
        """Unity StatsRecorder 로 보낸 값들의 평균 (호출 시 초기화)"""
        out = {}
        for key, values in self._stats.get_and_reset_stats().items():
            if values:
                out[key] = float(np.mean([v for v, _ in values]))
        return out

    @property
    def difficulty(self) -> float:
        if self.fixed_difficulty is not None:
            return float(self.fixed_difficulty)
        return float(self.curriculum.value) if self.curriculum else 1.0
