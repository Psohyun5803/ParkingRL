using Unity.InferenceEngine;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// 메뉴 [Parking > Use Trained Model] : 씬의 모든 에이전트에 학습된 .onnx 를 넣고 Inference Only 로 전환
/// 메뉴 [Parking > Back to Training Mode] : 다시 Default(학습 연결) 로 되돌림
/// </summary>
public static class ParkingModelSwitcher
{
    const string DefaultModelPath = "Assets/src/car_agent/Models/CarParking_ppo06.onnx";

    [MenuItem("Parking/Use Trained Model (Inference)")]
    static void UseTrainedModel()
    {
        // Project 창에서 .onnx 를 선택해 두었으면 그걸, 아니면 기본 모델 사용
        var model = Selection.activeObject as ModelAsset;
        if (model == null) model = AssetDatabase.LoadAssetAtPath<ModelAsset>(DefaultModelPath);
        if (model == null)
        {
            Debug.LogError($"모델을 찾을 수 없음: {DefaultModelPath}");
            return;
        }
        int n = Apply(bp =>
        {
            bp.Model = model;
            bp.BehaviorType = BehaviorType.InferenceOnly;
            bp.InferenceDevice = InferenceDevice.Default;
        });
        Debug.Log($"에이전트 {n}개에 모델 '{model.name}' 적용 (Inference Only). ▶ Play 로 확인하세요.");
    }

    [MenuItem("Parking/Back to Training Mode (Default)")]
    static void BackToTraining()
    {
        int n = Apply(bp => bp.BehaviorType = BehaviorType.Default);
        Debug.Log($"에이전트 {n}개를 Default(학습 모드)로 되돌림.");
    }

    static int Apply(System.Action<BehaviorParameters> action)
    {
        var scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
        int n = 0;
        foreach (var root in scene.GetRootGameObjects())
        {
            foreach (var bp in root.GetComponentsInChildren<BehaviorParameters>(true))
            {
                Undo.RecordObject(bp, "Switch Parking Model");
                action(bp);
                EditorUtility.SetDirty(bp);
                n++;
            }
        }
        if (n > 0) EditorSceneManager.MarkSceneDirty(scene);
        return n;
    }
}
