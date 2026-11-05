using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// 주차 강화학습 에이전트.
///
/// 행동 (Continuous 2): [0] throttle(+전진/-후진), [1] steer(+우/-좌)
/// 관측 (Vector 6):  목표 칸의 상대 위치(x,z), 상대 방향(sin,cos), 속도, 조향각
///                   + RayPerceptionSensor3D (장애물 거리)
/// 보상:
///   - 거리/정렬 potential 기반 shaping
///   - 매 스텝 시간 패널티
///   - 주차 성공 +2 (정렬도에 비례해 추가)
///   - 충돌 / 이탈 -1 후 종료
///
/// 커리큘럼: 환경 파라미터 "difficulty" (0=쉬움 ~ 1=원래 난이도)
///   - 스폰 위치: 칸 바로 앞 + 칸 방향  →  주차장 아무 곳 + 아무 방향
///   - 성공 조건: easy* 값  →  success* 값
///   - 파라미터가 없으면(Heuristic 테스트 등) difficulty = 1
///
/// 모든 위치는 부모(환경 루트) 기준 로컬 좌표라 환경을 여러 개 복제해 병렬 학습 가능.
/// </summary>
[RequireComponent(typeof(Move))]
public class CarAgent : Agent
{
    [Header("환경 참조")]
    [Tooltip("주차 칸 (위치=칸 중심, forward=칸 방향)")]
    public Transform[] slots;
    [Tooltip("각 칸에 세워진 차 (slots 와 같은 순서)")]
    public GameObject[] parkedCars;
    [Tooltip("목표 칸 표시용 오브젝트 (콜라이더 없음)")]
    public Transform targetMarker;

    [Header("스폰 영역 (환경 루트 로컬 x,z) - difficulty=1 일 때")]
    public Vector2 spawnMin = new Vector2(-7f, -8f);
    public Vector2 spawnMax = new Vector2(7f, 3f);
    public float spawnHeight = 0.25f;
    [Range(0f, 1f)] public float parkedCarProbability = 0.7f;

    [Header("주차칸 치수 (ParkingEnvBuilder 와 동일하게)")]
    public float slotWidth = 1.6f;
    public float slotDepth = 2.6f;
    public float lineWidth = 0.06f;

    [Header("성공 조건 - difficulty=1 일 때")]
    public float successDistance = 0.35f;      // m (칸 중심까지)
    [Tooltip("칸 선과의 각도 오차 허용치 (deg)")]
    public float successMaxAngle = 5f;
    [Tooltip("차 모서리와 선 사이 최소 여유 (m). 0 = 선에 닿기만 해도 실패")]
    public float successLineMargin = 0f;
    public float successMaxSpeed = 0.3f;       // m/s
    [Tooltip("true 면 전면/후면 주차 모두 인정")]
    public bool allowBothDirections = true;
    [Tooltip("true 면 후진주차만 성공으로 인정 (차 앞부분이 칸 입구 쪽을 향해야 함). allowBothDirections 보다 우선")]
    public bool reverseOnly = false;

    [Header("커리큘럼 - difficulty=0 일 때 값")]
    [Tooltip("칸 중심 기준, 칸 forward 방향으로 몇 m 에서 스폰할지 (min, max). 음수 = 칸 앞(입구 쪽)")]
    public Vector2 easySpawnAlong = new Vector2(-4f, -2.5f);
    [Tooltip("칸 중심 기준, 칸 오른쪽 방향으로 몇 m 에서 스폰할지 (min, max). 평행주차는 차로 쪽")]
    public Vector2 easySpawnLateral = new Vector2(-0.5f, 0.5f);
    [Tooltip("칸 방향 기준 스폰 각도 오차 (deg)")]
    public float easySpawnYawNoise = 15f;
    public float easySuccessDistance = 0.8f;
    public float easySuccessMaxAngle = 30f;
    [Tooltip("쉬울 때는 선을 이만큼(m) 넘어도 허용 (음수 = 넘어도 됨)")]
    public float easySuccessLineMargin = -0.3f;
    public float easySuccessMaxSpeed = 0.8f;
    [Tooltip("파라미터 없이 실행할 때(Heuristic 등) 사용할 난이도")]
    [Range(0f, 1f)] public float defaultDifficulty = 1f;

    [Header("보상")]
    public float distanceWeight = 0.2f;
    public float alignWeight = 0.5f;
    public float alignRadius = 3f;             // 이 거리 안에서만 정렬 보상
    public float successReward = 2f;
    public float collisionPenalty = -1f;
    [Tooltip("차 중심이 목표 칸 안에 있는데 선을 밟고 있으면 초당 받는 벌점")]
    public float lineStepPenaltyPerSec = -0.1f;

    [Header("동물 장애물 (없으면 비워 둠)")]
    public Animal[] animals;
    [Tooltip("difficulty 0 / 1 일 때 나오는 동물 수")]
    public Vector2Int animalCount = new Vector2Int(1, 3);
    [Tooltip("difficulty 0 일 때 동물 속도 범위 (m/s). 0 = 가만히 있음")]
    public Vector2 easyAnimalSpeedRange = new Vector2(0.3f, 0.6f);
    [Tooltip("difficulty 1 일 때 동물 속도 범위 (m/s)")]
    public Vector2 animalSpeed = new Vector2(0.4f, 1.0f);
    [Tooltip("이 확률로 차와 목표 칸 사이 경로 위에 동물을 놓음 (피하는 연습)")]
    [Range(0f, 1f)] public float animalOnPathChance = 0.5f;
    [Tooltip("스폰 시 차와의 최소 거리 (m)")]
    public float animalMinSpawnDist = 2f;
    [Tooltip("동물과 부딪히면 받는 벌점 (벽 충돌보다 크게)")]
    public float animalHitPenalty = -2f;

    [Header("동물 대기 (진행 방향에 동물이 있으면 멈춰 기다리기)")]
    [Tooltip("차가 가려는 방향(전진/후진)으로 범퍼에서 이 거리(m)까지 차 폭만큼 BoxCast")]
    public float waitRayLength = 2.5f;
    [Tooltip("이 속도(m/s) 미만이면 멈춘 것으로 봄. 멈춰 있고 진행 경로에 동물이 걸리면 시간 패널티 없음")]
    public float waitMaxSpeed = 0.15f;
    [Tooltip("동물과 닿았을 때 차가 접촉 지점 쪽으로 이 속도(m/s) 이상 움직이고 있었으면 차 잘못(벌점+종료). 미만이면 동물이 와서 박은 것 → 벌점 없음")]
    public float animalFaultMaxApproach = 0.15f;

    [Header("디버그")]
    [Tooltip("화면 좌상단에 상태 표시 (첫 번째 에이전트만)")]
    public bool showHud = true;
    [Tooltip("에피소드 종료 이유를 Console 에 출력 (학습 중에는 자동으로 꺼짐)")]
    public bool logEpisodeEnd = true;

    enum EndType { Success, Collision, Fall, Timeout, AnimalHit }

    Move move;
    Transform envRoot;
    Transform target;
    float prevPotential;
    float difficulty = 1f;
    float curSuccessDist, curSuccessAngle, curSuccessMargin, curSuccessSpeed;
    Vector3 carCenter;      // 차체 박스 중심 (차 로컬)
    Vector2 carHalfSize;    // 차체 박스 반폭(x), 반길이(z)
    bool endRecorded;
    bool firstEpisode = true;
    bool waiting;           // 동물 때문에 멈춰 기다리는 중 (시간 패널티 면제)
    int waitSteps;
    float travelDir = 1f;   // +1 전진 / -1 후진 (마지막으로 움직인 방향)
    int animalBumps;        // 이번 에피소드에 동물이 와서 박은 횟수 (차 잘못 아님)

    static CarAgent hudOwner;
    string lastEndReason = "-";
    readonly int[] endCounts = new int[5];
    static readonly int[] totalCounts = new int[5];   // 씬의 모든 env 합계 (평가용)

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void ResetStatics()
    {
        hudOwner = null;
        System.Array.Clear(totalCounts, 0, totalCounts.Length);
    }

    public override void Initialize()
    {
        move = GetComponent<Move>();
        move.manualControl = false;   // 입력은 에이전트가 넣는다
        // Unity 창이 포커스를 잃어도(터미널 클릭 등) 시뮬레이션이 멈추지 않도록
        Application.runInBackground = true;
        envRoot = transform.parent != null ? transform.parent : transform;
        if (hudOwner == null) hudOwner = this;

        // 차체 크기 (선 침범 판정용)
        var box = GetComponent<BoxCollider>();
        if (box != null)
        {
            Vector3 s = transform.lossyScale;
            carCenter = box.center;
            carHalfSize = new Vector2(box.size.x * s.x * 0.5f, box.size.z * s.z * 0.5f);
        }
        else
        {
            carCenter = Vector3.zero;
            carHalfSize = new Vector2(0.5f, 0.95f);
        }
    }

    public override void OnEpisodeBegin()
    {
        // 직전 에피소드가 성공/충돌/추락 없이 끝났으면 = MaxStep 시간초과
        if (!firstEpisode && !endRecorded) RecordEnd(EndType.Timeout, "시간초과");
        firstEpisode = false;
        endRecorded = false;
        waitSteps = 0;
        animalBumps = 0;
        waiting = false;
        travelDir = reverseOnly ? -1f : 1f;

        // 0) 난이도 → 이번 에피소드 성공 조건
        difficulty = Mathf.Clamp01(
            Academy.Instance.EnvironmentParameters.GetWithDefault("difficulty", defaultDifficulty));
        curSuccessDist = Mathf.Lerp(easySuccessDistance, successDistance, difficulty);
        curSuccessAngle = Mathf.Lerp(easySuccessMaxAngle, successMaxAngle, difficulty);
        curSuccessMargin = Mathf.Lerp(easySuccessLineMargin, successLineMargin, difficulty);
        curSuccessSpeed = Mathf.Lerp(easySuccessMaxSpeed, successMaxSpeed, difficulty);

        // 1) 목표 칸 선택 + 나머지 칸 랜덤으로 채우기
        int targetIdx = Random.Range(0, slots.Length);
        target = slots[targetIdx];
        for (int i = 0; i < parkedCars.Length; i++)
            if (parkedCars[i])
                parkedCars[i].SetActive(i != targetIdx && Random.value < parkedCarProbability);

        if (targetMarker)
            targetMarker.SetPositionAndRotation(target.position + Vector3.up * 0.01f, target.rotation);

        // 2) 스폰: 쉬움(칸 바로 앞) ~ 어려움(주차장 아무 곳)을 difficulty 로 보간
        Vector3 slotLocal = envRoot.InverseTransformPoint(target.position);
        Vector3 slotFwd = envRoot.InverseTransformDirection(target.forward);
        slotFwd.y = 0f; slotFwd.Normalize();
        Vector3 slotRight = Vector3.Cross(Vector3.up, slotFwd);

        Vector3 nearPos = slotLocal
                          + slotFwd * Random.Range(easySpawnAlong.x, easySpawnAlong.y)
                          + slotRight * Random.Range(easySpawnLateral.x, easySpawnLateral.y);
        Vector3 farPos = new Vector3(
            Random.Range(spawnMin.x, spawnMax.x), 0f, Random.Range(spawnMin.y, spawnMax.y));
        Vector3 localPos = Vector3.Lerp(nearPos, farPos, difficulty);
        localPos.y = spawnHeight;

        float slotYaw = Mathf.Atan2(slotFwd.x, slotFwd.z) * Mathf.Rad2Deg;
        // 양방향 허용 시 절반은 칸을 등지고 스폰 → 후진 주차 연습
        // 후진주차만 허용이면 항상 칸을 등지고 스폰 (쉬운 단계에서 그대로 후진하면 들어감)
        float flip = reverseOnly ? 180f
                   : (allowBothDirections && Random.value < 0.5f) ? 180f : 0f;
        float yawNoise = Mathf.Lerp(easySpawnYawNoise, 180f, difficulty);
        float yaw = slotYaw + flip + Random.Range(-yawNoise, yawNoise);

        Quaternion rot = envRoot.rotation * Quaternion.Euler(0f, yaw, 0f);
        move.ResetCar(envRoot.TransformPoint(localPos), rot);

        // 3) 동물 배치
        PlaceAnimals(localPos, slotLocal);

        prevPotential = Potential();
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // 목표 칸의 차량 기준 상대 위치
        Vector3 rel = transform.InverseTransformPoint(target.position);
        sensor.AddObservation(Mathf.Clamp(rel.x / 10f, -1f, 1f));
        sensor.AddObservation(Mathf.Clamp(rel.z / 10f, -1f, 1f));

        // 목표 칸 방향의 차량 기준 상대 각도
        Vector3 relFwd = transform.InverseTransformDirection(target.forward);
        sensor.AddObservation(relFwd.x);   // sin
        sensor.AddObservation(relFwd.z);   // cos

        sensor.AddObservation(move.NormalizedSpeed);
        sensor.AddObservation(move.NormalizedSteer);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var a = actions.ContinuousActions;
        move.SetInput(a[0], a[1]);

        // 시간 패널티 (빨리 주차하도록). 동물이 가까이 있어서 멈춰 기다리는 중이면 면제
        waiting = IsWaitingForAnimal();
        if (waiting) waitSteps++;
        else if (MaxStep > 0) AddReward(-1f / MaxStep);

        // potential 기반 shaping
        float phi = Potential();
        AddReward(phi - prevPotential);
        prevPotential = phi;

        // 칸 안에 들어와서 선을 밟고 있으면 지속 벌점 (선 밟은 채로 버티는 것 방지)
        // 진입할 때 앞 선을 지나는 건 차 중심이 칸 밖이라 벌점 없음
        if (IsCenterInsideSlot() && LineMargin() < curSuccessMargin)
            AddReward(lineStepPenaltyPerSec * Time.fixedDeltaTime);

        // 맵 밖으로 떨어짐
        if (transform.position.y < envRoot.position.y - 1f)
        {
            SetReward(collisionPenalty);
            RecordEnd(EndType.Fall, "추락");
            EndEpisode();
            return;
        }

        // 주차 성공
        if (PlanarDistance() < curSuccessDist
            && AngleError() < curSuccessAngle
            && LineMargin() >= curSuccessMargin
            && Mathf.Abs(move.CurrentSpeed) < curSuccessSpeed)
        {
            // 정렬이 정확할수록 보너스 (각도 0° → x1.0, 허용치 끝 → x0.5)
            float precision = 1f - 0.5f * AngleError() / Mathf.Max(curSuccessAngle, 0.01f);
            AddReward(successReward * precision);
            RecordEnd(EndType.Success, "주차성공");
            EndEpisode();
        }
    }

    void OnCollisionEnter(Collision collision)
    {
        if (endRecorded) return;
        // 동물 먼저 확인 (낮은 고양이를 밟고 올라가면 바닥 접촉처럼 보일 수 있음)
        var animal = collision.collider.GetComponentInParent<Animal>();
        if (animal != null)
        {
            if (!HandleAnimalContact(collision, animal)) animalBumps++;
            return;
        }
        if (Move.IsGroundContact(collision)) return;
        // 벽 / 주차된 차와 충돌
        AddReward(collisionPenalty);
        RecordEnd(EndType.Collision, $"충돌({collision.gameObject.name})");
        EndEpisode();
    }

    void RecordEnd(EndType type, string reason)
    {
        endRecorded = true;
        endCounts[(int)type]++;
        totalCounts[(int)type]++;
        lastEndReason = $"{reason} @step {StepCount}, reward {GetCumulativeReward():F2}";

        // TensorBoard 에 성공률/충돌률/시간초과율 기록 (summary 구간 평균)
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("Parking/SuccessRate", type == EndType.Success ? 1f : 0f);
        stats.Add("Parking/CollisionRate", type == EndType.Collision ? 1f : 0f);
        stats.Add("Parking/TimeoutRate", type == EndType.Timeout ? 1f : 0f);
        if (animals != null && animals.Length > 0)
        {
            stats.Add("Parking/AnimalHitRate", type == EndType.AnimalHit ? 1f : 0f);
            stats.Add("Parking/WaitSeconds", waitSteps * Time.fixedDeltaTime);   // 에피소드당 기다린 시간
            stats.Add("Parking/AnimalBumps", animalBumps);                       // 동물이 와서 박은 횟수
        }
        stats.Add("Parking/Difficulty", difficulty);

        if (logEpisodeEnd && !Academy.Instance.IsCommunicatorOn)
            Debug.Log($"[{envRoot.name}] 에피소드 종료: {lastEndReason}");
    }

    static string TotalSummary()
    {
        int n = 0;
        foreach (int c in totalCounts) n += c;
        if (n == 0) return "[전체 env] 아직 끝난 에피소드 없음";
        return $"[전체 env {n}판] 성공률 {100f * totalCounts[0] / n:F1}%  충돌 {100f * totalCounts[1] / n:F1}%  " +
               $"시간초과 {100f * totalCounts[3] / n:F1}%  동물 {100f * totalCounts[4] / n:F1}%";
    }

    void OnGUI()
    {
        if (!showHud || hudOwner != this || target == null) return;
        string text =
            $"[{envRoot.name}]  Step {StepCount} / {MaxStep}   난이도 {difficulty:F2}\n" +
            $"거리   {PlanarDistance():F2} m   (성공 < {curSuccessDist:F2})\n" +
            $"각도   {AngleError():F1}°      (성공 < {curSuccessAngle:F1}°)\n" +
            $"선여유 {LineMargin():F2} m   (성공 ≥ {curSuccessMargin:F2}, 음수=선 밟음)" +
            (IsCenterInsideSlot() && LineMargin() < curSuccessMargin ? "  ← 선 벌점 중!" : "") + "\n" +
            $"속도   {move.CurrentSpeed:F2} m/s (성공 < {curSuccessSpeed:F2})" +
            (waiting ? "  ← 동물 대기 중 (시간 패널티 없음)" : "") + "\n" +
            $"누적보상 {GetCumulativeReward():F3}\n" +
            $"마지막 종료: {lastEndReason}\n" +
            $"성공 {endCounts[0]} / 충돌 {endCounts[1]} / 추락 {endCounts[2]} / 시간초과 {endCounts[3]} / 동물 {endCounts[4]}\n" +
            TotalSummary();
        GUI.Box(new Rect(10, 10, 460, 162), GUIContent.none);
        GUI.Label(new Rect(20, 15, 440, 157), text);
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.ContinuousActions;
        a[0] = 0f; a[1] = 0f;
        var kb = Keyboard.current;
        if (kb == null) return;
        if (kb.wKey.isPressed || kb.upArrowKey.isPressed) a[0] += 1f;
        if (kb.sKey.isPressed || kb.downArrowKey.isPressed) a[0] -= 1f;
        if (kb.dKey.isPressed || kb.rightArrowKey.isPressed) a[1] += 1f;
        if (kb.aKey.isPressed || kb.leftArrowKey.isPressed) a[1] -= 1f;
    }

    // ================== 보조 함수 ==================

    float PlanarDistance()
    {
        Vector3 d = target.position - transform.position;
        d.y = 0f;
        return d.magnitude;
    }

    /// <summary>칸 선과의 각도 오차 (deg). 양방향 허용이면 0~90, 아니면 0~180</summary>
    float AngleError()
    {
        Vector3 f = transform.forward; f.y = 0f;
        Vector3 t = target.forward; t.y = 0f;
        if (reverseOnly) return Vector3.Angle(f, -t);   // 차 앞이 칸 입구(칸 forward 반대)를 향해야 함
        float a = Vector3.Angle(f, t);
        return allowBothDirections ? Mathf.Min(a, 180f - a) : a;
    }

    /// <summary>정렬 점수: 0° → 1, 90° → 0 (각도에 선형이라 마지막 몇 도까지 보상 기울기가 유지됨)</summary>
    float Alignment()
    {
        return 1f - AngleError() / 90f;
    }

    /// <summary>
    /// 차 네 모서리 중 칸 경계(선 안쪽 가장자리)에 가장 가까운 여유 거리 (m).
    /// 양수 = 모든 모서리가 선 안쪽, 음수 = 선을 밟았거나 칸 밖으로 나감.
    /// </summary>
    float LineMargin()
    {
        float limitX = slotWidth * 0.5f - lineWidth * 0.5f;
        float limitZ = slotDepth * 0.5f - lineWidth * 0.5f;
        float margin = float.MaxValue;
        for (int sx = -1; sx <= 1; sx += 2)
        for (int sz = -1; sz <= 1; sz += 2)
        {
            Vector3 cornerLocal = carCenter + new Vector3(sx * carHalfSize.x, 0f, sz * carHalfSize.y);
            Vector3 p = target.InverseTransformPoint(transform.TransformPoint(cornerLocal));
            margin = Mathf.Min(margin, limitX - Mathf.Abs(p.x), limitZ - Mathf.Abs(p.z));
        }
        return margin;
    }

    /// <summary>차 중심(박스 중심)이 목표 칸 사각형 안에 있는지</summary>
    bool IsCenterInsideSlot()
    {
        Vector3 p = target.InverseTransformPoint(transform.TransformPoint(carCenter));
        return Mathf.Abs(p.x) < slotWidth * 0.5f && Mathf.Abs(p.z) < slotDepth * 0.5f;
    }

    /// <summary>
    /// 동물 배치. difficulty 에 따라 수/속도 증가.
    /// 일부는 차와 목표 칸 사이 경로 위에, 나머지는 동물 영역 아무 곳에. 차와는 최소 거리 유지.
    /// </summary>
    void PlaceAnimals(Vector3 carLocal, Vector3 slotLocal)
    {
        if (animals == null || animals.Length == 0) return;
        int count = Mathf.Clamp(Mathf.RoundToInt(Mathf.Lerp(animalCount.x, animalCount.y, difficulty)),
                                0, animals.Length);
        Vector3 slotFwd = envRoot.InverseTransformDirection(target.forward);
        slotFwd.y = 0f; slotFwd.Normalize();
        Vector3 entry = slotLocal - slotFwd * (slotDepth * 0.5f + 0.8f);   // 칸 입구 바로 앞

        for (int i = 0; i < animals.Length; i++)
        {
            var an = animals[i];
            if (an == null) continue;
            bool on = i < count || an.manualControl;   // 직접 조종하는 동물은 항상 등장
            an.gameObject.SetActive(on);
            if (!on) continue;

            float spd = Mathf.Lerp(Random.Range(easyAnimalSpeedRange.x, easyAnimalSpeedRange.y),
                                   Random.Range(animalSpeed.x, animalSpeed.y), difficulty);
            Vector3 pos = Vector3.zero;
            for (int tries = 0; tries < 30; tries++)
            {
                if (Random.value < animalOnPathChance)
                    pos = Vector3.Lerp(carLocal, entry, Random.Range(0.2f, 0.8f))
                          + new Vector3(Random.Range(-0.8f, 0.8f), 0f, Random.Range(-0.8f, 0.8f));
                else
                    pos = new Vector3(Random.Range(an.areaMin.x, an.areaMax.x), 0f,
                                      Random.Range(an.areaMin.y, an.areaMax.y));
                pos.x = Mathf.Clamp(pos.x, an.areaMin.x, an.areaMax.x);
                pos.z = Mathf.Clamp(pos.z, an.areaMin.y, an.areaMax.y);
                Vector3 d = pos - carLocal; d.y = 0f;
                Vector3 de = pos - entry; de.y = 0f;
                // 칸 입구를 완전히 막지 않도록 입구와도 거리 유지
                if (d.magnitude >= animalMinSpawnDist && de.magnitude >= 1.2f) break;
            }
            an.ResetAnimal(pos, spd, transform);
        }
    }

    /// <summary>동물이 먼저 와서 닿은 뒤 붙은 채로 차가 그쪽으로 밀고 가면 그때부터 차 잘못</summary>
    void OnCollisionStay(Collision collision)
    {
        if (endRecorded) return;
        var animal = collision.collider.GetComponentInParent<Animal>();
        if (animal != null) HandleAnimalContact(collision, animal);
    }

    /// <summary>
    /// 누가 박았는지 구분: 차가 접촉 지점 쪽으로 움직이고 있었으면 차 잘못(벌점+종료, true 반환),
    /// 아니면(멈춰 있거나, 동물이 옆/반대편에서 와서 닿음) 동물 잘못 → 벌점/종료 없음 (false)
    /// </summary>
    bool HandleAnimalContact(Collision collision, Animal animal)
    {
        float approach = CarApproachSpeed(collision);
        if (approach < animalFaultMaxApproach) return false;
        AddReward(animalHitPenalty);
        RecordEnd(EndType.AnimalHit, $"동물과 충돌({animal.name}, 접근속도 {approach:F2} m/s)");
        EndEpisode();
        return true;
    }

    /// <summary>
    /// 차가 접촉 지점 쪽으로 움직이던 속도 (m/s). 차 속도 벡터를 차 중심→접촉점 방향에 투영.
    /// 앞/뒤 범퍼로 박으면 ≈ |속도|, 옆구리에 동물이 와서 닿으면 ≈ 0, 멈춰 있으면 0.
    /// (Move 가 매 스텝 속도를 직접 지정하므로 동물에게 밀린 속도는 포함되지 않음)
    /// </summary>
    float CarApproachSpeed(Collision collision)
    {
        int n = collision.contactCount;
        if (n == 0) return Mathf.Abs(move.CurrentSpeed);
        Vector3 p = Vector3.zero;
        for (int i = 0; i < n; i++) p += collision.GetContact(i).point;
        p /= n;
        Vector3 toContact = p - transform.TransformPoint(carCenter);
        toContact.y = 0f;
        if (toContact.sqrMagnitude < 1e-6f) return Mathf.Abs(move.CurrentSpeed);
        Vector3 carVel = transform.forward * move.CurrentSpeed;
        carVel.y = 0f;
        return Vector3.Dot(carVel, toContact.normalized);
    }

    /// <summary>
    /// 차가 멈춰 있고, 진행 방향(마지막으로 움직이던 방향: 전진 or 후진)으로 쏜
    /// 차 폭만큼의 BoxCast 에 가장 먼저 걸린 것이 동물이면 '기다리는 중'.
    /// (주차된 차/벽이 동물보다 앞에 있으면 해당 없음)
    /// </summary>
    bool IsWaitingForAnimal()
    {
        if (animals == null || animals.Length == 0) return false;
        float spd = move.CurrentSpeed;
        if (Mathf.Abs(spd) > 0.05f) travelDir = Mathf.Sign(spd);   // 움직이는 동안 방향 기억
        if (Mathf.Abs(spd) >= waitMaxSpeed) return false;
        return AnimalOnPath(out _);
    }

    bool AnimalOnPath(out RaycastHit nearest)
    {
        Vector3 dir = transform.forward * travelDir;
        dir.y = 0f; dir.Normalize();
        Vector3 center = transform.TransformPoint(carCenter);
        // 범퍼 바로 앞(뒤)에서 시작, 높이는 바닥 위 0.25m (고양이 키 0.4m 도 걸리도록)
        Vector3 origin = center + dir * (carHalfSize.y - 0.05f);
        origin.y = envRoot.position.y + 0.25f;
        Vector3 half = new Vector3(carHalfSize.x, 0.15f, 0.05f);

        nearest = default;
        float best = float.MaxValue;
        var hits = Physics.BoxCastAll(origin, half, dir, transform.rotation, waitRayLength,
                                      Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore);
        foreach (var h in hits)
        {
            if (h.collider.transform.IsChildOf(transform)) continue;   // 자기 자신
            if (h.distance <= 0f && h.point == Vector3.zero) continue; // 시작부터 겹친 것 (바닥 등)
            if (h.distance < best) { best = h.distance; nearest = h; }
        }
        bool animal = best < float.MaxValue && nearest.collider.GetComponentInParent<Animal>() != null;
#if UNITY_EDITOR
        Debug.DrawRay(origin, dir * (best < float.MaxValue ? best : waitRayLength), animal ? Color.red : Color.yellow);
#endif
        return animal;
    }

    /// <summary>목표에 가까울수록, 가까이서 정렬될수록 커지는 potential</summary>
    float Potential()
    {
        float dist = PlanarDistance();
        float w = Mathf.Clamp01(1f - dist / alignRadius);
        return -distanceWeight * dist + alignWeight * w * Alignment();
    }
}
