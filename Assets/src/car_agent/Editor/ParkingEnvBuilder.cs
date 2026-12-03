using System.Collections.Generic;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// 메뉴 [Parking > Build ...] 로 주차 학습 씬을 자동 생성.
///
/// 직각주차 (Perpendicular): 20x20m 주차장, 북쪽 벽 앞에 1.6 x 2.6m 칸 7개 (칸 방향 = 벽 쪽 +z)
/// 평행주차 (Parallel)     : 20x20m 도로, 북쪽 벽(연석)을 따라 1.6 x 3.0m 칸 5개 (칸 방향 = 도로 방향 +x)
///                          쉬운 단계에서는 목표 칸 옆 차로에 나란히 스폰
/// 후진주차 + 동물          : 직각주차 맵 + 후진주차만 성공 인정 + 돌아다니는 강아지/고양이 (부딪히면 큰 벌점)
/// </summary>
public static class ParkingEnvBuilder
{
    const string CarPrefabPath = "Assets/CartoonCarFree/Prefabs/FreeCar.prefab";
    const string MatDir = "Assets/src/car_agent/Materials";
    const string DogPrefabPath = "Assets/PolyOne/Cartoon Dog, Cat/Prefab/SM_CartoonAnimal_Dog.prefab";
    const string CatPrefabPath = "Assets/PolyOne/Cartoon Dog, Cat/Prefab/SM_CartoonAnimal_Cat.prefab";
    const string AnimalTag = "Animal";

    const float Half = 10f;          // 주차장 반폭
    const float WallThick = 0.3f;
    const float LineW = 0.06f;
    const float EnvSpacing = 25f;

    enum Layout { Perpendicular, Parallel, ReverseAnimals }

    class LayoutSpec
    {
        public string scenePath;
        public int slotCount;
        public float slotWidth;      // 칸 로컬 x (차 폭 방향)
        public float slotDepth;      // 칸 로컬 z (차 길이 방향)
        public Vector2 spawnMin, spawnMax;
        public Vector2 easyAlong, easyLateral;
        public int maxStep;
        public bool reverseOnly;
        public bool animals;
        public Vector2 animalAreaMin, animalAreaMax;
    }

    static LayoutSpec Spec(Layout layout)
    {
        if (layout == Layout.ReverseAnimals)
            return new LayoutSpec
            {
                scenePath = "Assets/Scenes/ReverseParkingAnimals.unity",
                slotCount = 7, slotWidth = 1.6f, slotDepth = 2.6f,
                spawnMin = new Vector2(-7f, -8f), spawnMax = new Vector2(7f, 3f),
                easyAlong = new Vector2(-4f, -2.5f), easyLateral = new Vector2(-0.5f, 0.5f),
                maxStep = 4000,
                reverseOnly = true,
                animals = true,
                // 칸 앞 선(z=6.2) 보다 아래쪽 차로 영역에서만 돌아다님
                animalAreaMin = new Vector2(-8.5f, -8.5f), animalAreaMax = new Vector2(8.5f, 5.6f),
            };
        if (layout == Layout.Perpendicular)
            return new LayoutSpec
            {
                scenePath = "Assets/Scenes/ParkingTraining.unity",
                slotCount = 7, slotWidth = 1.6f, slotDepth = 2.6f,
                spawnMin = new Vector2(-7f, -8f), spawnMax = new Vector2(7f, 3f),
                easyAlong = new Vector2(-4f, -2.5f), easyLateral = new Vector2(-0.5f, 0.5f),
                maxStep = 3000,
            };
        return new LayoutSpec
        {
            scenePath = "Assets/Scenes/ParallelParkingTraining.unity",
            slotCount = 5, slotWidth = 1.6f, slotDepth = 3.0f,   // 차 길이 1.89m -> 칸 길이 약 1.6배
            spawnMin = new Vector2(-8f, -8f), spawnMax = new Vector2(8f, 6f),
            // 칸 오른쪽(=도로 쪽 -z)으로 1.6~2.2m, 앞뒤로 -1~+1.5m : 목표 칸 옆 차로에 나란히
            easyAlong = new Vector2(-1f, 1.5f), easyLateral = new Vector2(1.6f, 2.2f),
            maxStep = 4000,
        };
    }

    [MenuItem("Parking/Build Training Scene (1 env)")]
    static void Build1() => Build(1, Layout.Perpendicular);

    [MenuItem("Parking/Build Training Scene (9 envs, 병렬학습)")]
    static void Build9() => Build(9, Layout.Perpendicular);

    [MenuItem("Parking/Build Parallel Parking Scene (1 env)")]
    static void BuildParallel1() => Build(1, Layout.Parallel);

    [MenuItem("Parking/Build Parallel Parking Scene (9 envs, 병렬학습)")]
    static void BuildParallel9() => Build(9, Layout.Parallel);

    [MenuItem("Parking/Build Reverse Parking + Animals Scene (1 env)")]
    static void BuildAnimals1() => Build(1, Layout.ReverseAnimals);

    [MenuItem("Parking/Build Reverse Parking + Animals Scene (9 envs, 병렬학습)")]
    static void BuildAnimals9() => Build(9, Layout.ReverseAnimals);

    // ------------------------------------------------------------------ 독립 실행 파일 (SB3 알고리즘 비교용)
    const string PlayerScenePath = "Assets/Scenes/Build/ParkingTraining9_Player.unity";
    const string PlayerExePath = "Builds/ParkingTraining9/ParkingTraining.exe";

    /// <summary>
    /// 직각주차 9 envs 씬을 별도 파일로 새로 만들고 (Behavior Type = Default)
    /// Windows 실행 파일로 빌드 → rl/run_algo_compare.py 가 에디터 없이 여러 개 동시에 실행.
    /// 기존 ParkingTraining.unity 는 건드리지 않음.
    /// </summary>
    [MenuItem("Parking/Build Standalone Player (직각주차 9 envs, 알고리즘 비교용)")]
    static void BuildPlayerPerpendicular()
    {
        System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(PlayerScenePath));
        AssetDatabase.Refresh();
        string scene = Build(9, Layout.Perpendicular, PlayerScenePath);
        if (scene == null) return;

        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { scene },
            locationPathName = PlayerExePath,
            target = BuildTarget.StandaloneWindows64,
            options = BuildOptions.None,
        });
        var s = report.summary;
        if (s.result == UnityEditor.Build.Reporting.BuildResult.Succeeded)
            Debug.Log($"실행 파일 빌드 완료: {System.IO.Path.GetFullPath(PlayerExePath)} ({s.totalSize / 1e6:F0} MB, {s.totalTime.TotalSeconds:F0}s)");
        else
            Debug.LogError($"빌드 실패: {s.result}, 오류 {s.totalErrors}개 (Console 확인)");
    }

    /// <returns>저장한 씬 경로 (실패 시 null)</returns>
    static string Build(int envCount, Layout layout, string scenePathOverride = null)
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return null;

        var carPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(CarPrefabPath);
        if (carPrefab == null)
        {
            Debug.LogError($"차 프리팹을 찾을 수 없음: {CarPrefabPath}");
            return null;
        }

        var spec = Spec(layout);
        GameObject dogPrefab = null, catPrefab = null;
        if (spec.animals)
        {
            dogPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(DogPrefabPath);
            catPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(CatPrefabPath);
            if (dogPrefab == null || catPrefab == null)
            {
                Debug.LogError($"강아지/고양이 프리팹을 찾을 수 없음: {DogPrefabPath}, {CatPrefabPath}");
                return null;
            }
            EnsureTag(AnimalTag);
        }
        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

        var mats = new Dictionary<string, Material>
        {
            ["ground"] = GetMat("Ground", new Color(0.25f, 0.25f, 0.27f)),
            ["wall"] = GetMat("Wall", new Color(0.8f, 0.7f, 0.5f)),
            ["line"] = GetMat("Line", Color.white),
            ["target"] = GetMat("Target", new Color(0.2f, 0.9f, 0.3f)),
        };

        int cols = Mathf.CeilToInt(Mathf.Sqrt(envCount));
        for (int i = 0; i < envCount; i++)
        {
            var pos = new Vector3((i % cols) * EnvSpacing, 0f, (i / cols) * EnvSpacing);
            BuildEnv($"ParkingEnv_{i}", pos, carPrefab, mats, layout, spec, dogPrefab, catPrefab);
        }

        // 카메라: 첫 번째 환경을 내려다보도록
        var cam = Camera.main;
        if (cam != null)
            cam.transform.SetPositionAndRotation(new Vector3(0f, 20f, -14f), Quaternion.Euler(55f, 0f, 0f));

        string path = scenePathOverride ?? spec.scenePath;
        EditorSceneManager.SaveScene(scene, path);
        Debug.Log($"{layout} 주차 학습 씬 생성 완료: {path} (환경 {envCount}개)");
        return path;
    }

    static void BuildEnv(string name, Vector3 origin, GameObject carPrefab, Dictionary<string, Material> mats,
                         Layout layout, LayoutSpec spec, GameObject dogPrefab, GameObject catPrefab)
    {
        var root = new GameObject(name).transform;
        root.position = origin;

        // 바닥 (윗면이 y=0)
        Box("Ground", root, new Vector3(0f, -0.1f, 0f), new Vector3(Half * 2f, 0.2f, Half * 2f), mats["ground"], true);

        // 벽 (평행주차에서는 북쪽 벽 = 연석 역할)
        Box("Wall_N", root, new Vector3(0f, 0.5f, Half), new Vector3(Half * 2f, 1f, WallThick), mats["wall"], true);
        Box("Wall_S", root, new Vector3(0f, 0.5f, -Half), new Vector3(Half * 2f, 1f, WallThick), mats["wall"], true);
        Box("Wall_E", root, new Vector3(Half, 0.5f, 0f), new Vector3(WallThick, 1f, Half * 2f), mats["wall"], true);
        Box("Wall_W", root, new Vector3(-Half, 0.5f, 0f), new Vector3(WallThick, 1f, Half * 2f), mats["wall"], true);

        var slotsRoot = new GameObject("Slots").transform;
        slotsRoot.SetParent(root, false);
        var slots = new Transform[spec.slotCount];
        var parked = new GameObject[spec.slotCount];

        if (layout != Layout.Parallel)
            BuildPerpendicularSlots(root, slotsRoot, carPrefab, mats, spec, slots, parked);
        else
            BuildParallelSlots(root, slotsRoot, carPrefab, mats, spec, slots, parked);

        // 목표 칸 표시 (위치/회전은 에피소드마다 CarAgent 가 옮김)
        var marker = Box("TargetMarker", root, slots[0].localPosition + Vector3.up * 0.01f,
            new Vector3(spec.slotWidth * 0.8f, 0.01f, spec.slotDepth * 0.8f), mats["target"], false);
        marker.transform.localRotation = slots[0].localRotation;

        // 에이전트 차
        var agentGo = (GameObject)PrefabUtility.InstantiatePrefab(carPrefab, root);
        agentGo.name = "AgentCar";
        agentGo.transform.localPosition = new Vector3(0f, 0.25f, -4f);
        agentGo.transform.localRotation = Quaternion.identity;

        var rb = agentGo.AddComponent<Rigidbody>();
        rb.mass = 1000f;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;

        agentGo.AddComponent<Move>();
        var agent = agentGo.AddComponent<CarAgent>();
        agent.slots = slots;
        agent.parkedCars = parked;
        agent.targetMarker = marker.transform;
        agent.slotWidth = spec.slotWidth;
        agent.slotDepth = spec.slotDepth;
        agent.lineWidth = LineW;
        agent.spawnMin = spec.spawnMin;
        agent.spawnMax = spec.spawnMax;
        agent.easySpawnAlong = spec.easyAlong;
        agent.easySpawnLateral = spec.easyLateral;
        agent.MaxStep = spec.maxStep;
        agent.reverseOnly = spec.reverseOnly;

        if (spec.animals)
        {
            // 강아지 1 + 고양이 2 (difficulty 에 따라 1 ~ 3 마리 활성화)
            agent.animals = new[]
            {
                MakeAnimal(root, dogPrefab, "Dog_0", 0.55f, "A_CartoonAnimal-Dog_Run", "A_CartoonAnimal-Dog_Idle", spec),
                MakeAnimal(root, catPrefab, "Cat_0", 0.40f, "A_CartoonAnimal-Cat__Run", "A_CartoonAnimal-Cat_Idle", spec),
                MakeAnimal(root, catPrefab, "Cat_1", 0.40f, "A_CartoonAnimal-Cat__Run", "A_CartoonAnimal-Cat_Idle", spec),
            };
        }

        var bp = agentGo.GetComponent<BehaviorParameters>();
        if (bp == null) bp = agentGo.AddComponent<BehaviorParameters>();
        bp.BehaviorName = "CarParking";   // 관측/행동이 같으므로 같은 이름 (같은 yaml 사용 가능)
        bp.BrainParameters.VectorObservationSize = 6;
        bp.BrainParameters.NumStackedVectorObservations = 1;
        bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(2);

        var dr = agentGo.AddComponent<DecisionRequester>();
        dr.DecisionPeriod = 5;
        dr.TakeActionsBetweenDecisions = true;

        var ray = agentGo.AddComponent<RayPerceptionSensorComponent3D>();
        ray.SensorName = "ObstacleRays";
        if (spec.animals)
        {
            ray.DetectableTags = new List<string> { AnimalTag };  // 동물인지 아닌지 구분
            ray.RaysPerDirection = 12;             // 25개 광선 (작은 동물을 놓치지 않게 촘촘히)
            ray.ObservationStacks = 2;             // 직전 관측도 같이 -> 동물이 움직이는 방향 파악
        }
        else
        {
            ray.DetectableTags = new List<string>();   // 태그 없이 거리만 감지
            ray.RaysPerDirection = 8;                  // 17개 광선
        }
        ray.MaxRayDegrees = 180f;                  // 360도 전방위
        ray.SphereCastRadius = 0.1f;
        ray.RayLength = 8f;
        // 동물 버전은 광선을 낮게 (고양이 키 0.4m 도 맞도록)
        ray.StartVerticalOffset = spec.animals ? 0f : 0.2f;
        ray.EndVerticalOffset = spec.animals ? 0f : 0.2f;
    }

    // ------------------------------------------------------------------ 직각주차
    static void BuildPerpendicularSlots(Transform root, Transform slotsRoot, GameObject carPrefab,
        Dictionary<string, Material> mats, LayoutSpec spec, Transform[] slots, GameObject[] parked)
    {
        const float rowZ = 7.5f;
        float startX = -(spec.slotCount - 1) * spec.slotWidth * 0.5f;

        for (int i = 0; i < spec.slotCount; i++)
        {
            var slot = new GameObject($"Slot_{i}").transform;
            slot.SetParent(slotsRoot, false);
            slot.localPosition = new Vector3(startX + i * spec.slotWidth, 0f, rowZ);
            slot.localRotation = Quaternion.identity; // forward = +z (벽 쪽)
            slots[i] = slot;
            parked[i] = ParkedCar(root, carPrefab, i, slot, 0f);
        }

        for (int i = 0; i <= spec.slotCount; i++)
        {
            float x = startX - spec.slotWidth * 0.5f + i * spec.slotWidth;
            Box($"Line_{i}", slotsRoot, new Vector3(x, 0.005f, rowZ), new Vector3(LineW, 0.01f, spec.slotDepth), mats["line"], false);
        }
        Box("Line_Front", slotsRoot, new Vector3(0f, 0.005f, rowZ - spec.slotDepth * 0.5f),
            new Vector3(spec.slotCount * spec.slotWidth, 0.01f, LineW), mats["line"], false);
    }

    // ------------------------------------------------------------------ 평행주차
    static void BuildParallelSlots(Transform root, Transform slotsRoot, GameObject carPrefab,
        Dictionary<string, Material> mats, LayoutSpec spec, Transform[] slots, GameObject[] parked)
    {
        // 칸 줄은 북쪽 벽(연석)에 붙어 있음: 벽 안쪽면 - 0.15m 여유 - 칸 폭/2
        float rowZ = Half - WallThick * 0.5f - 0.15f - spec.slotWidth * 0.5f;
        float startX = -(spec.slotCount - 1) * spec.slotDepth * 0.5f;

        for (int i = 0; i < spec.slotCount; i++)
        {
            var slot = new GameObject($"Slot_{i}").transform;
            slot.SetParent(slotsRoot, false);
            slot.localPosition = new Vector3(startX + i * spec.slotDepth, 0f, rowZ);
            slot.localRotation = Quaternion.Euler(0f, 90f, 0f); // forward = +x (도로 방향), right = -z (차로 쪽)
            slots[i] = slot;
            parked[i] = ParkedCar(root, carPrefab, i, slot, 90f);
        }

        float rowLen = spec.slotCount * spec.slotDepth;
        // 칸 사이 구분선 (도로를 가로지르는 짧은 선)
        for (int i = 0; i <= spec.slotCount; i++)
        {
            float x = startX - spec.slotDepth * 0.5f + i * spec.slotDepth;
            Box($"Line_{i}", slotsRoot, new Vector3(x, 0.005f, rowZ), new Vector3(LineW, 0.01f, spec.slotWidth), mats["line"], false);
        }
        // 차로 쪽 / 연석 쪽 긴 선
        Box("Line_Road", slotsRoot, new Vector3(0f, 0.005f, rowZ - spec.slotWidth * 0.5f),
            new Vector3(rowLen, 0.01f, LineW), mats["line"], false);
        Box("Line_Curb", slotsRoot, new Vector3(0f, 0.005f, rowZ + spec.slotWidth * 0.5f),
            new Vector3(rowLen, 0.01f, LineW), mats["line"], false);
    }

    // ------------------------------------------------------------------ 동물
    /// <summary>프리팹을 원하는 키(m)로 스케일하고, 발이 땅에 닿게 + 콜라이더/Animal 컴포넌트 추가</summary>
    static Animal MakeAnimal(Transform root, GameObject prefab, string name, float height,
                             string runState, string idleState, LayoutSpec spec)
    {
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab, root);
        go.name = name;
        go.tag = AnimalTag;
        go.transform.localPosition = Vector3.zero;
        go.transform.localRotation = Quaternion.identity;
        go.transform.localScale = Vector3.one;

        // 원래 크기 측정 -> 원하는 키에 맞춰 균일 스케일
        Bounds b = RendererBounds(go);
        float scale = b.size.y > 1e-4f ? height / b.size.y : 1f;
        go.transform.localScale = Vector3.one * scale;
        b = RendererBounds(go);

        // 콜라이더: 루트 로컬 기준 박스 (몸통 크기)
        var col = go.AddComponent<BoxCollider>();
        col.center = go.transform.InverseTransformPoint(b.center);
        Vector3 size = b.size / scale;
        col.size = size;

        var rb = go.AddComponent<Rigidbody>();
        rb.isKinematic = true;
        rb.useGravity = false;

        var an = go.AddComponent<Animal>();
        an.groundY = go.transform.localPosition.y - (b.min.y - root.position.y);
        an.areaMin = spec.animalAreaMin;
        an.areaMax = spec.animalAreaMax;
        an.runState = runState;
        an.idleState = idleState;

        // 시작 위치 (에피소드마다 CarAgent 가 다시 배치)
        go.transform.localPosition = new Vector3(0f, an.groundY, 0f);
        return an;
    }

    static Bounds RendererBounds(GameObject go)
    {
        var rs = go.GetComponentsInChildren<Renderer>();
        if (rs.Length == 0) return new Bounds(go.transform.position, Vector3.one * 0.3f);
        var b = rs[0].bounds;
        for (int i = 1; i < rs.Length; i++) b.Encapsulate(rs[i].bounds);
        return b;
    }

    static void EnsureTag(string tag)
    {
        var tagManager = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
        var tags = tagManager.FindProperty("tags");
        for (int i = 0; i < tags.arraySize; i++)
            if (tags.GetArrayElementAtIndex(i).stringValue == tag) return;
        tags.InsertArrayElementAtIndex(tags.arraySize);
        tags.GetArrayElementAtIndex(tags.arraySize - 1).stringValue = tag;
        tagManager.ApplyModifiedProperties();
    }

    static GameObject ParkedCar(Transform root, GameObject carPrefab, int i, Transform slot, float baseYaw)
    {
        var car = (GameObject)PrefabUtility.InstantiatePrefab(carPrefab, root);
        car.name = $"ParkedCar_{i}";
        car.transform.localPosition = slot.localPosition + Vector3.up * 0.25f;
        car.transform.localRotation = Quaternion.Euler(0f, baseYaw + (Random.value < 0.5f ? 0f : 180f), 0f);
        return car;
    }

    static GameObject Box(string name, Transform parent, Vector3 localPos, Vector3 size, Material mat, bool collider)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
        go.name = name;
        go.transform.SetParent(parent, false);
        go.transform.localPosition = localPos;
        go.transform.localScale = size;
        go.GetComponent<Renderer>().sharedMaterial = mat;
        if (!collider) Object.DestroyImmediate(go.GetComponent<Collider>());
        return go;
    }

    static Material GetMat(string name, Color color)
    {
        string path = $"{MatDir}/{name}.mat";
        var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (mat != null) return mat;

        if (!AssetDatabase.IsValidFolder(MatDir))
            AssetDatabase.CreateFolder("Assets/src/car_agent", "Materials");

        var shader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
        mat = new Material(shader);
        mat.SetColor("_BaseColor", color);
        mat.color = color;
        AssetDatabase.CreateAsset(mat, path);
        return mat;
    }
}
