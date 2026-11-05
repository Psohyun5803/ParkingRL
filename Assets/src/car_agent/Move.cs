using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// 주차 강화학습용 자동차 이동 스크립트 (Kinematic Bicycle Model).
///
/// - 강화학습 에이전트는 SetInput(throttle, steer) 로 [-1, 1] 범위의 연속 행동을 넣는다.
/// - manualControl 을 켜면 키보드(WASD / 방향키, Space=브레이크)로 직접 테스트할 수 있다.
/// - 물리는 Rigidbody(비-kinematic)를 쓰되 속도를 직접 지정하므로,
///   WheelCollider 보다 결정적이고 학습이 안정적이며 OnCollisionEnter 도 정상적으로 발생한다.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class Move : MonoBehaviour
{
    [Header("차량 제원")]
    [Tooltip("앞바퀴축 ~ 뒷바퀴축 거리 (m). FreeCar 프리팹 기준 약 1.02")]
    public float wheelBase = 1.02f;
    [Tooltip("최대 조향각 (deg)")]
    public float maxSteerAngle = 35f;
    [Tooltip("조향 속도 (deg/s) - 핸들을 꺾는 속도")]
    public float steerSpeed = 120f;

    [Header("속도")]
    [Tooltip("최대 전진 속도 (m/s)")]
    public float maxForwardSpeed = 4f;
    [Tooltip("최대 후진 속도 (m/s)")]
    public float maxReverseSpeed = 2.5f;
    [Tooltip("가속도 (m/s^2)")]
    public float acceleration = 4f;
    [Tooltip("브레이크 감속도 (m/s^2)")]
    public float brakeDeceleration = 8f;
    [Tooltip("입력이 없을 때 자연 감속 (m/s^2)")]
    public float coastDeceleration = 1.5f;

    [Header("수동 조작 (테스트용)")]
    public bool manualControl = true;

    [Header("바퀴 시각효과 (선택)")]
    [Tooltip("비워두면 'wheel' 이 이름에 들어간 자식을 자동으로 찾는다")]
    public Transform[] frontWheels;
    public Transform[] rearWheels;
    public float wheelRadius = 0.2f;
    [Tooltip("바퀴 메시의 회전(굴림) 축 (로컬)")]
    public Vector3 wheelSpinAxis = Vector3.right;

    // ---- 상태 (관측값으로 사용) ----
    /// <summary>현재 차량 진행방향 속도 (m/s, 후진이면 음수)</summary>
    public float CurrentSpeed { get; private set; }
    /// <summary>현재 조향각 (deg)</summary>
    public float CurrentSteerAngle { get; private set; }
    /// <summary>정규화된 속도 [-1, 1]</summary>
    public float NormalizedSpeed =>
        CurrentSpeed >= 0 ? CurrentSpeed / maxForwardSpeed : CurrentSpeed / maxReverseSpeed;
    /// <summary>정규화된 조향각 [-1, 1]</summary>
    public float NormalizedSteer => CurrentSteerAngle / maxSteerAngle;

    Rigidbody rb;
    float throttleInput;   // [-1, 1] : +전진 / -후진
    float steerInput;      // [-1, 1] : +우회전 / -좌회전
    bool brakeInput;

    Quaternion[] frontBaseRot, rearBaseRot;
    float wheelSpinAngle;

    void Reset()
    {
        // 컴포넌트를 처음 붙였을 때 Rigidbody 기본 설정
        var body = GetComponent<Rigidbody>();
        body.mass = 1000f;
        body.interpolation = RigidbodyInterpolation.Interpolate;
        body.collisionDetectionMode = CollisionDetectionMode.Continuous;
    }

    void Awake()
    {
        rb = GetComponent<Rigidbody>();
        rb.isKinematic = false;
        // 전복 방지: 차는 Y축으로만 회전
        rb.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;

        // 바닥과의 마찰이 속도 제어를 방해하지 않도록 마찰 0 재질 적용
        var col = GetComponent<Collider>();
        if (col != null && col.sharedMaterial == null)
        {
            col.sharedMaterial = new PhysicsMaterial("CarNoFriction")
            {
                dynamicFriction = 0f,
                staticFriction = 0f,
                frictionCombine = PhysicsMaterialCombine.Minimum,
                bounciness = 0f,
            };
        }

        AutoFindWheels();
        frontBaseRot = CacheRotations(frontWheels);
        rearBaseRot = CacheRotations(rearWheels);
    }

    // ================== 외부(에이전트) API ==================

    /// <summary>
    /// 에이전트 행동 입력. throttle: +전진/-후진, steer: +우/-좌. 모두 [-1, 1].
    /// </summary>
    public void SetInput(float throttle, float steer, bool brake = false)
    {
        throttleInput = Mathf.Clamp(throttle, -1f, 1f);
        steerInput = Mathf.Clamp(steer, -1f, 1f);
        brakeInput = brake;
    }

    /// <summary>에피소드 시작 시 차량 위치/상태 초기화</summary>
    public void ResetCar(Vector3 position, Quaternion rotation)
    {
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        rb.position = position;
        rb.rotation = rotation;
        transform.SetPositionAndRotation(position, rotation);

        CurrentSpeed = 0f;
        CurrentSteerAngle = 0f;
        throttleInput = steerInput = 0f;
        brakeInput = false;
    }

    // ================== 내부 로직 ==================

    void Update()
    {
        if (manualControl) ReadKeyboard();
        UpdateWheelVisuals();
    }

    void ReadKeyboard()
    {
        var kb = Keyboard.current;
        if (kb == null) return;

        float t = 0f, s = 0f;
        if (kb.wKey.isPressed || kb.upArrowKey.isPressed) t += 1f;
        if (kb.sKey.isPressed || kb.downArrowKey.isPressed) t -= 1f;
        if (kb.dKey.isPressed || kb.rightArrowKey.isPressed) s += 1f;
        if (kb.aKey.isPressed || kb.leftArrowKey.isPressed) s -= 1f;

        SetInput(t, s, kb.spaceKey.isPressed);
    }

    void FixedUpdate()
    {
        float dt = Time.fixedDeltaTime;

        // 1) 조향각: 목표 조향각으로 steerSpeed 만큼 서서히 이동
        float targetSteer = steerInput * maxSteerAngle;
        CurrentSteerAngle = Mathf.MoveTowards(CurrentSteerAngle, targetSteer, steerSpeed * dt);

        // 2) 속도
        float targetSpeed = throttleInput >= 0f
            ? throttleInput * maxForwardSpeed
            : throttleInput * maxReverseSpeed;

        float rate;
        if (brakeInput)
        {
            targetSpeed = 0f;
            rate = brakeDeceleration;
        }
        else if (Mathf.Approximately(throttleInput, 0f))
        {
            rate = coastDeceleration;
        }
        else if (Mathf.Sign(targetSpeed) != Mathf.Sign(CurrentSpeed) && Mathf.Abs(CurrentSpeed) > 0.01f)
        {
            rate = brakeDeceleration; // 진행 방향 반대 입력 = 브레이크처럼 동작
        }
        else
        {
            rate = acceleration;
        }
        CurrentSpeed = Mathf.MoveTowards(CurrentSpeed, targetSpeed, rate * dt);

        // 3) Kinematic Bicycle Model: yawRate = v / L * tan(δ)
        float yawRate = CurrentSpeed / wheelBase * Mathf.Tan(CurrentSteerAngle * Mathf.Deg2Rad); // rad/s

        Vector3 forward = transform.forward;
        forward.y = 0f;
        forward.Normalize();

        // 수평 속도만 직접 지정 (중력에 의한 y 속도는 유지)
        Vector3 v = forward * CurrentSpeed;
        v.y = rb.linearVelocity.y;
        rb.linearVelocity = v;
        rb.angularVelocity = new Vector3(0f, yawRate, 0f);
    }

    void OnCollisionStay(Collision collision)
    {
        // 벽 등에 막혀 실제로 움직이지 못하면 내부 속도도 실제 속도에 맞춰 줄임
        if (IsGroundContact(collision)) return;
        float actual = Vector3.Dot(rb.linearVelocity, transform.forward);
        if (Mathf.Abs(actual) < Mathf.Abs(CurrentSpeed))
            CurrentSpeed = actual;
    }

    /// <summary>접촉면 법선이 위를 향하면 바닥과의 접촉으로 간주</summary>
    public static bool IsGroundContact(Collision collision)
    {
        for (int i = 0; i < collision.contactCount; i++)
            if (collision.GetContact(i).normal.y < 0.7f) return false;
        return true;
    }

    // ================== 바퀴 시각효과 ==================

    void AutoFindWheels()
    {
        if ((frontWheels != null && frontWheels.Length > 0) ||
            (rearWheels != null && rearWheels.Length > 0)) return;

        var front = new System.Collections.Generic.List<Transform>();
        var rear = new System.Collections.Generic.List<Transform>();
        foreach (Transform child in GetComponentsInChildren<Transform>())
        {
            if (child == transform || !child.name.ToLower().Contains("wheel")) continue;
            // 로컬 z 가 + 면 앞바퀴, - 면 뒷바퀴
            float z = transform.InverseTransformPoint(child.position).z;
            (z > 0f ? front : rear).Add(child);
        }
        frontWheels = front.ToArray();
        rearWheels = rear.ToArray();
    }

    static Quaternion[] CacheRotations(Transform[] wheels)
    {
        if (wheels == null) return new Quaternion[0];
        var r = new Quaternion[wheels.Length];
        for (int i = 0; i < wheels.Length; i++) r[i] = wheels[i] ? wheels[i].localRotation : Quaternion.identity;
        return r;
    }

    void UpdateWheelVisuals()
    {
        if (wheelRadius > 0f)
            wheelSpinAngle += CurrentSpeed / wheelRadius * Mathf.Rad2Deg * Time.deltaTime;
        wheelSpinAngle %= 360f;

        Quaternion spin = Quaternion.AngleAxis(wheelSpinAngle, wheelSpinAxis);
        Quaternion steer = Quaternion.Euler(0f, CurrentSteerAngle, 0f);

        for (int i = 0; i < frontWheels.Length; i++)
            if (frontWheels[i]) frontWheels[i].localRotation = steer * frontBaseRot[i] * spin;
        for (int i = 0; i < rearWheels.Length; i++)
            if (rearWheels[i]) rearWheels[i].localRotation = rearBaseRot[i] * spin;
    }
}
