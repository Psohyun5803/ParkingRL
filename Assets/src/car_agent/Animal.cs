using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// 주차장을 돌아다니는 강아지/고양이 (장애물).
/// - CarAgent 가 에피소드마다 ResetAnimal() 로 위치/속도를 정해 줌
/// - 환경 루트 로컬 좌표의 사각형(areaMin~areaMax) 안에서 랜덤하게 걷다 멈췄다 함
/// - 차가 가까이 오면(dodgeRadius) 차 반대 방향으로 방향을 틀어 피함 (단, 완벽히 피하진 못함)
/// - 키네마틱 Rigidbody + BoxCollider 라서 차와 부딪히면 차의 OnCollisionEnter 가 호출됨
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class Animal : MonoBehaviour
{
    [Header("이동 영역 (환경 루트 로컬 x,z)")]
    public Vector2 areaMin = new Vector2(-8f, -8f);
    public Vector2 areaMax = new Vector2(8f, 5.8f);

    [Header("행동")]
    public float speed = 0.6f;               // m/s (ResetAnimal 에서 덮어씀)
    public Vector2 walkTime = new Vector2(1.5f, 4f);
    public Vector2 idleTime = new Vector2(0.5f, 2.5f);
    [Range(0f, 1f)] public float idleChance = 0.35f;
    public float dodgeRadius = 1.5f;
    public float turnSpeed = 240f;           // deg/s

    [Header("직접 조종 (I/J/K/L 이동, Shift 달리기)")]
    [Tooltip("체크하면 키보드로 이 동물을 움직임. 에피소드가 바뀌어도 위치 유지")]
    public bool manualControl = false;
    public float manualSpeed = 1.2f;
    public float manualRunSpeed = 2.5f;

    [Header("모델")]
    [Tooltip("발바닥이 땅에 닿도록 하는 로컬 y")]
    public float groundY = 0f;
    public string runState = "";
    public string idleState = "";

    Rigidbody rb;
    Animator anim;
    Transform envRoot;
    Transform car;
    float timer;
    bool walking;
    float heading;      // 환경 루트 기준 yaw (deg)
    int runHash, idleHash;
    bool placedOnce;
    bool inParkingEnv;

    Vector3 ToLocal(Vector3 world) => envRoot != null ? envRoot.InverseTransformPoint(world) : world;
    Vector3 ToWorld(Vector3 local) => envRoot != null ? envRoot.TransformPoint(local) : local;
    Quaternion RootRot => envRoot != null ? envRoot.rotation : Quaternion.identity;

    void Awake()
    {
        rb = GetComponent<Rigidbody>();
        rb.isKinematic = true;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        anim = MoveAnimatorToChild();
        // 콜라이더가 없으면(프리팹을 직접 놓은 경우) 몸통 크기에 맞춰 추가 -> 차와 충돌 판정 가능
        if (GetComponentInChildren<Collider>() == null)
        {
            var rs = GetComponentsInChildren<Renderer>();
            if (rs.Length > 0)
            {
                Bounds b = rs[0].bounds;
                foreach (var r in rs) b.Encapsulate(r.bounds);
                var col = gameObject.AddComponent<BoxCollider>();
                Vector3 s = transform.lossyScale;
                col.center = transform.InverseTransformPoint(b.center);
                col.size = new Vector3(b.size.x / s.x, b.size.y / s.y, b.size.z / s.z);
            }
        }
        // 부모가 없으면(SampleScene 등에 그냥 놓은 경우) 월드 좌표 기준으로 동작
        envRoot = transform.parent;
        inParkingEnv = envRoot != null && envRoot.GetComponentInChildren<CarAgent>(true) != null;
        // 지금 놓인 높이를 바닥 높이로 사용, 지금 바라보는 방향에서 시작
        groundY = ToLocal(transform.position).y;
        heading = (Quaternion.Inverse(RootRot) * transform.rotation).eulerAngles.y;
        // 애니메이션 상태 이름이 비어 있으면 클립 이름에서 자동으로 찾음 (프리팹을 직접 놓은 경우)
        if (string.IsNullOrEmpty(runState)) runState = FindClip("Run");
        if (string.IsNullOrEmpty(idleState)) idleState = FindClip("Idle");
        runHash = Animator.StringToHash(runState);
        idleHash = Animator.StringToHash(idleState);
        if (!manualControl && speed > 0.01f) SetWalking(true);
    }

    /// <summary>
    /// 이 에셋의 애니메이션은 루트 오브젝트("" 경로)의 위치/회전/크기 커브를 갖고 있어서
    /// Animator 가 루트에 있으면 매 프레임 위치를 덮어써 이동이 안 됨.
    /// → 실행 시 자식 "Model" 을 만들어 메시/뼈와 Animator 를 그 아래로 옮긴다.
    ///   (애니메이션은 Model 만 움직이고, 이동/회전은 이 루트가 담당)
    /// </summary>
    Animator MoveAnimatorToChild()
    {
        var rootAnim = GetComponent<Animator>();
        if (rootAnim == null)
        {
            var a = GetComponentInChildren<Animator>();
            if (a != null) a.applyRootMotion = false;
            return a;
        }

        var ctrl = rootAnim.runtimeAnimatorController;
        var avatar = rootAnim.avatar;
        var culling = rootAnim.cullingMode;
        bool wasEnabled = rootAnim.enabled;

        var model = new GameObject("Model").transform;
        model.SetParent(transform, false);
        var children = new System.Collections.Generic.List<Transform>();
        foreach (Transform c in transform)
            if (c != model) children.Add(c);
        foreach (var c in children) c.SetParent(model, false);   // 로컬 값 유지 -> 뼈 경로(Root/Spine/...) 그대로

        DestroyImmediate(rootAnim);
        var anim = model.gameObject.AddComponent<Animator>();
        anim.runtimeAnimatorController = ctrl;
        anim.avatar = avatar;
        anim.cullingMode = culling;
        anim.applyRootMotion = false;
        anim.enabled = wasEnabled;
        return anim;
    }

    string FindClip(string keyword)
    {
        if (anim == null || anim.runtimeAnimatorController == null) return "";
        foreach (var clip in anim.runtimeAnimatorController.animationClips)
            if (clip.name.Contains(keyword)) return clip.name;
        return "";
    }

    /// <summary>에피소드 시작 시 호출. localPos 는 환경 루트 로컬 좌표.</summary>
    public void ResetAnimal(Vector3 localPos, float moveSpeed, Transform carTransform)
    {
        car = carTransform;
        if (manualControl && placedOnce) return;   // 직접 조종 중이면 위치 유지
        placedOnce = true;
        speed = moveSpeed;
        heading = Random.Range(0f, 360f);
        localPos.y = groundY;
        transform.SetPositionAndRotation(ToWorld(localPos),
                                         RootRot * Quaternion.Euler(0f, heading, 0f));
        rb.position = transform.position;
        rb.rotation = transform.rotation;
        SetWalking(speed > 0.01f && Random.value > idleChance);
    }

    void SetWalking(bool w)
    {
        walking = w;
        timer = w ? Random.Range(walkTime.x, walkTime.y) : Random.Range(idleTime.x, idleTime.y);
        if (w) heading += Random.Range(-90f, 90f);
        PlayState(w ? runHash : idleHash, true);
    }

    void PlayState(int hash, bool force)
    {
        if (anim == null || hash == 0 || !anim.HasState(0, hash)) return;
        // 애니메이션 클립이 Loop 꺼져 있어서 끝나면 다시 재생
        var st = anim.GetCurrentAnimatorStateInfo(0);
        if (force || st.shortNameHash != hash || st.normalizedTime >= 1f)
            anim.Play(hash, 0, 0f);
    }

    void FixedUpdate()
    {
        if (manualControl)
        {
            ManualMove();
            return;
        }

        if (speed <= 0.01f)
        {
            PlayState(idleHash, false);
            return;
        }

        timer -= Time.fixedDeltaTime;
        if (timer <= 0f) SetWalking(!walking || Random.value > idleChance);

        Vector3 local = ToLocal(rb.position);

        // 차가 가까우면 피함: 차 반대 방향으로 머리를 돌리고 걷기
        if (car != null)
        {
            Vector3 away = local - ToLocal(car.position);
            away.y = 0f;
            if (away.magnitude < dodgeRadius)
            {
                if (!walking) SetWalking(true);
                heading = Mathf.MoveTowardsAngle(heading, Mathf.Atan2(away.x, away.z) * Mathf.Rad2Deg,
                                                 turnSpeed * Time.fixedDeltaTime);
            }
        }

        if (walking)
        {
            // 영역 경계에 가까우면 안쪽으로 방향 전환
            Vector3 dir = Quaternion.Euler(0f, heading, 0f) * Vector3.forward;
            Vector3 next = local + dir * speed * Time.fixedDeltaTime;
            if (next.x < areaMin.x || next.x > areaMax.x || next.z < areaMin.y || next.z > areaMax.y)
            {
                Vector3 center = new Vector3((areaMin.x + areaMax.x) * 0.5f, 0f, (areaMin.y + areaMax.y) * 0.5f);
                Vector3 toC = center - local;
                heading = Mathf.Atan2(toC.x, toC.z) * Mathf.Rad2Deg + Random.Range(-45f, 45f);
                dir = Quaternion.Euler(0f, heading, 0f) * Vector3.forward;
                next = local + dir * speed * Time.fixedDeltaTime;
            }
            next.y = groundY;
            rb.MovePosition(ToWorld(next));
            rb.MoveRotation(RootRot * Quaternion.Euler(0f, heading, 0f));
            if (anim != null) anim.speed = Mathf.Clamp(speed / 0.8f, 0.5f, 2f);
            PlayState(runHash, false);
        }
        else
        {
            if (anim != null) anim.speed = 1f;
            PlayState(idleHash, false);
        }
    }

    /// <summary>
    /// 키보드 조종. 카메라가 +z 방향을 보고 있으므로 화면 기준:
    /// I = 위(+z), K = 아래(-z), J = 왼쪽(-x), L = 오른쪽(+x), Shift = 달리기.
    /// 영역 제한 없이 주차장 안 어디든 갈 수 있음 (벽 밖으로는 못 나감).
    /// </summary>
    void ManualMove()
    {
        var kb = Keyboard.current;
        Vector3 input = Vector3.zero;
        if (kb != null)
        {
            if (kb.iKey.isPressed) input.z += 1f;
            if (kb.kKey.isPressed) input.z -= 1f;
            if (kb.jKey.isPressed) input.x -= 1f;
            if (kb.lKey.isPressed) input.x += 1f;
        }

        if (input.sqrMagnitude < 0.01f)
        {
            if (anim != null) anim.speed = 1f;
            PlayState(idleHash, false);
            return;
        }

        bool run = kb.leftShiftKey.isPressed || kb.rightShiftKey.isPressed;
        float spd = run ? manualRunSpeed : manualSpeed;
        input.Normalize();

        Vector3 local = ToLocal(rb.position);
        Vector3 next = local + input * spd * Time.fixedDeltaTime;
        if (inParkingEnv)   // 주차장 안에서는 벽 밖으로 못 나감
        {
            next.x = Mathf.Clamp(next.x, -9.5f, 9.5f);
            next.z = Mathf.Clamp(next.z, -9.5f, 9.5f);
        }
        next.y = groundY;

        heading = Mathf.MoveTowardsAngle(heading, Mathf.Atan2(input.x, input.z) * Mathf.Rad2Deg,
                                         720f * Time.fixedDeltaTime);
        rb.MovePosition(ToWorld(next));
        rb.MoveRotation(RootRot * Quaternion.Euler(0f, heading, 0f));
        if (anim != null) anim.speed = Mathf.Clamp(spd / 0.8f, 0.5f, 2.5f);
        PlayState(runHash, false);
    }
}
