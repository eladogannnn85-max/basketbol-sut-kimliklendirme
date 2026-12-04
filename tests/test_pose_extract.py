from types import SimpleNamespace

import numpy as np

from shot_id.pose import extract


def test_image_landmark_scaling_preserves_aspect_ratio_and_z_scale():
    landmark = SimpleNamespace(x=0.25, y=0.5, z=-0.1, visibility=0.7)
    image_point = extract._landmarks_to_array([landmark], scale_x=1920.0, scale_y=1080.0)
    world_point = extract._landmarks_to_array([landmark])

    assert np.allclose(image_point[0], [480.0, 540.0, -192.0, 0.7])
    assert np.allclose(world_point[0], [0.25, 0.5, -0.1, 0.7])


def test_pose_api_selection_prefers_legacy_solutions():
    legacy_api = SimpleNamespace(solutions=SimpleNamespace(pose=object()))
    assert extract._select_pose_api(legacy_api) == "solutions"


def test_pose_api_selection_uses_importable_tasks(monkeypatch):
    tasks_api = SimpleNamespace(BaseOptions=object())
    vision_api = SimpleNamespace(
        PoseLandmarker=object(), PoseLandmarkerOptions=object(), RunningMode=object()
    )

    def fake_import(name):
        if name == "mediapipe.tasks.python":
            return tasks_api
        assert name == "mediapipe.tasks.python.vision"
        return vision_api

    monkeypatch.setattr(extract.importlib, "import_module", fake_import)
    assert extract._select_pose_api(SimpleNamespace()) == "tasks"


def test_pose_api_selection_reports_unavailable_tasks(monkeypatch):
    def fake_import(_name):
        raise ModuleNotFoundError("not installed")

    monkeypatch.setattr(extract.importlib, "import_module", fake_import)
    assert extract._select_pose_api(SimpleNamespace()) is None


def test_pose_api_selection_rejects_incomplete_tasks_api(monkeypatch):
    def fake_import(name):
        if name == "mediapipe.tasks.python":
            return SimpleNamespace(BaseOptions=object())
        return SimpleNamespace(PoseLandmarker=object())

    monkeypatch.setattr(extract.importlib, "import_module", fake_import)
    assert extract._select_pose_api(SimpleNamespace()) is None
