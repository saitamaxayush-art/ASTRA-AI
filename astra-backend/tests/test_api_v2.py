"""
Pytest Suite for ASTRA API v2 (Dataset v2 Kelvin Data Layer & Reconstruction)
===========================================================================
File: tests/test_api_v2.py
"""

import json

import pytest
from fastapi.testclient import TestClient

from app.data.dataset_v2 import list_scenes
from app.main import app

client = TestClient(app)


@pytest.fixture(scope="module")
def sample_scene():
    scenes = list_scenes("data/raw")
    assert len(scenes) >= 1, "No Dataset v2 scenes found in data/raw"
    matching = [s for s in scenes if "2024-01-05_00" in s["hours"]]
    scene = matching[0] if matching else scenes[0]
    assert scene["scan_count"] >= 4
    return {
        "scene_id": scene["scene_id"],
        "t0_scan": 0,
        "t1_scan": 3,
        "bbox": [2624, 2048, 3136, 2560],
    }


def test_unknown_scene_id_returns_404(sample_scene):
    r_region = client.post(
        "/region",
        json={
            "scene_id": "nonexistent_scene_9999",
            "t0_scan": 0,
            "t1_scan": 1,
            "bbox": sample_scene["bbox"],
            "include_png": False,
        },
    )
    assert r_region.status_code == 404
    assert "not found" in r_region.json()["detail"].lower()

    r_recon = client.post(
        "/reconstruct",
        json={
            "scene_id": "nonexistent_scene_9999",
            "t0_scan": 0,
            "t1_scan": 1,
            "bbox": sample_scene["bbox"],
            "methods": ["linear"],
            "t_values": [0.5],
            "include_png": False,
        },
    )
    assert r_recon.status_code == 404
    assert "not found" in r_recon.json()["detail"].lower()


def test_bbox_out_of_bounds_and_invalid_size(sample_scene):
    r_oob = client.post(
        "/region",
        json={
            "scene_id": sample_scene["scene_id"],
            "t0_scan": 0,
            "t1_scan": 3,
            "bbox": [5200, 5200, 5712, 5712],
            "include_png": False,
        },
    )
    assert r_oob.status_code == 422

    r_small = client.post(
        "/region",
        json={
            "scene_id": sample_scene["scene_id"],
            "t0_scan": 0,
            "t1_scan": 3,
            "bbox": [1000, 1000, 1064, 1064],
            "include_png": False,
        },
    )
    assert r_small.status_code == 422


def test_bbox_containing_invalid_pixels_returns_422(sample_scene):
    r_reg = client.post(
        "/region",
        json={
            "scene_id": sample_scene["scene_id"],
            "t0_scan": 0,
            "t1_scan": 3,
            "bbox": [0, 0, 512, 512],
            "include_png": False,
        },
    )
    assert r_reg.status_code == 422
    assert "invalid pixel" in r_reg.json()["detail"].lower()


def test_flagged_dropout_scan_returns_422(sample_scene):
    scenes = list_scenes("data/raw")
    drop_scene = [s for s in scenes if "2024-04-05_04" in s["hours"]][0]
    r_drop = client.post(
        "/reconstruct",
        json={
            "scene_id": drop_scene["scene_id"],
            "t0_scan": 8,
            "t1_scan": 10,
            "bbox": sample_scene["bbox"],
            "methods": ["linear"],
            "t_values": [0.5],
            "include_png": False,
        },
    )
    assert r_drop.status_code == 422
    assert "dropout" in r_drop.json()["detail"].lower()


def test_missing_ground_truth_returns_nulls_without_crash(sample_scene):
    resp = client.post(
        "/reconstruct",
        json={
            **sample_scene,
            "methods": ["linear"],
            "t_values": [0.5],
            "include_png": False,
        },
    )
    assert resp.status_code == 200
    res = resp.json()["results"][0]
    assert res["kind"] == "reconstructed"
    assert res["ground_truth_matched"] is None
    assert res["metrics"]["mse"] is None
    assert res["metrics"]["rmse"] is None
    assert res["metrics"]["mae"] is None
    assert res["metrics"]["psnr_db"] is None
    assert res["metrics"]["ssim"] is None
    assert res["metrics"]["cold_pixel_rmse"] is None
    assert res["metrics"]["reason"]
    assert res["residual"] is None
    assert res["spearman_confidence_error"] is None


@pytest.mark.parametrize("bad_t", [-0.1, 1.05])
def test_t_outside_zero_one_rejected(sample_scene, bad_t):
    resp = client.post(
        "/reconstruct",
        json={
            **sample_scene,
            "methods": ["linear"],
            "t_values": [bad_t],
            "include_png": False,
        },
    )
    assert resp.status_code == 422


def test_units_shapes_and_legacy_methods_refused(sample_scene):
    r_reg = client.post("/region", json={**sample_scene, "include_png": False})
    assert r_reg.status_code == 200
    reg = r_reg.json()
    assert reg["units"] == "K"
    assert reg["data_range_kelvin"] == 170.0
    assert reg["bbox_size"] == [512, 512]
    assert reg["n_pixels"] == 262144
    assert reg["t0"]["kind"] == "observed"
    assert reg["t1"]["kind"] == "observed"
    assert all(g["kind"] == "observed" for g in reg["ground_truths"])

    r_rec = client.post(
        "/reconstruct",
        json={
            **sample_scene,
            "methods": ["farneback"],
            "t_values": [1.0 / 3.0],
            "include_png": False,
        },
    )
    assert r_rec.status_code == 200
    rec = r_rec.json()
    assert rec["units"] == "K"
    assert rec["data_range_kelvin"] == 170.0
    assert rec["bbox_size"] == [512, 512]
    assert rec["n_pixels"] == 262144
    item = rec["results"][0]
    assert item["kind"] == "reconstructed"
    assert item["confidence"]["label"] == "heuristic"
    assert item["residual"]["units"] == "K"
    assert item["metrics"]["mse"] is not None
    assert item["metrics"]["rmse"] is not None

    for legacy_m in ("raft_refined", "direct_synthesis"):
        r_leg = client.post(
            "/reconstruct",
            json={
                **sample_scene,
                "methods": [legacy_m],
                "t_values": [0.5],
                "include_png": False,
            },
        )
        assert r_leg.status_code == 422


def test_cache_hit_returns_identical_results(sample_scene):
    payload = {
        **sample_scene,
        "methods": ["farneback"],
        "t_values": [2.0 / 3.0],
        "include_png": False,
    }
    first = client.post("/reconstruct", json=payload).json()["results"][0]
    second = client.post("/reconstruct", json=payload).json()["results"][0]
    assert second["cached"] is True
    assert first["min_kelvin"] == second["min_kelvin"]
    assert first["max_kelvin"] == second["max_kelvin"]
    assert first["metrics"] == second["metrics"]
    assert first["spearman_confidence_error"] == second["spearman_confidence_error"]


def test_export_gif_png_json(sample_scene):
    base = {
        **sample_scene,
        "method": "linear",
        "t_values": [1.0 / 3.0, 2.0 / 3.0],
    }

    r_json = client.post("/export", json={**base, "format": "json"})
    assert r_json.status_code == 200
    assert "application/json" in r_json.headers["content-type"]
    parsed = json.loads(r_json.content)
    assert parsed["units"] == "K"
    assert parsed["data_range_kelvin"] == 170.0
    assert len(parsed["results"]) == 2

    r_png = client.post("/export", json={**base, "format": "png"})
    assert r_png.status_code == 200
    assert r_png.headers["content-type"] == "image/png"
    assert r_png.content[:4] == b"\x89PNG"

    r_gif = client.post("/export", json={**base, "format": "gif"})
    assert r_gif.status_code == 200
    assert r_gif.headers["content-type"] == "image/gif"
    assert r_gif.content[:3] == b"GIF"
    assert r_gif.headers["x-display-mapping-min-k"] == "170.0"
    assert r_gif.headers["x-display-mapping-max-k"] == "340.0"
    assert r_gif.headers["x-display-mapping-inverted"] == "true"


def test_get_scenes_lists_day_blocks_gaps_and_quality():
    resp = client.get("/scenes")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 40
    s0 = data["scenes"][0]
    assert "id" in s0
    assert "date" in s0
    assert len(s0["gaps_minutes"]) > 0
    assert 10 in s0["gaps_minutes"]
    assert len(s0["scans"]) >= 6
    assert "timestamp_start" in s0["scans"][0]
    assert s0["scans"][0]["quality_status"] in ("ok", "ok_masked", "bad_pixels", "dropout")


def test_scene_preview_valid_and_invalid_ids(sample_scene):
    r_ok = client.get(f"/scenes/{sample_scene['scene_id']}/preview?scan=0&size=256")
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "image/png"
    assert r_ok.content[:4] == b"\x89PNG"
    assert r_ok.headers["x-display-mapping-min-k"] == "170.0"
    assert r_ok.headers["x-display-mapping-max-k"] == "340.0"
    assert r_ok.headers["x-display-mapping-inverted"] == "true"
    assert r_ok.headers["x-display-only"] == "true"

    r_404 = client.get("/scenes/nonexistent_scene_9999/preview?scan=0&size=256")
    assert r_404.status_code == 404

    r_422 = client.get(f"/scenes/{sample_scene['scene_id']}/preview?scan=999&size=256")
    assert r_422.status_code == 422


def test_methods_and_cors_headers():
    r_m = client.get("/methods", headers={"Origin": "http://localhost:5173"})
    assert r_m.status_code == 200
    assert r_m.headers.get("access-control-allow-origin") == "http://localhost:5173"
    for m in r_m.json()["methods"]:
        for field in ("id", "name", "kind", "status", "description"):
            assert field in m


def test_astra_device_switch(monkeypatch):
    import torch
    from app.processing.methods import get_astra_device

    monkeypatch.setenv("ASTRA_DEVICE", "cpu")
    assert get_astra_device().type == "cpu"
    h_cpu = client.get("/health").json()
    assert h_cpu["device"] == "cpu"
    assert h_cpu["astra_device_env"] == "cpu"
    assert "quality_summary" in h_cpu
    assert "models_loaded" in h_cpu

    monkeypatch.setenv("ASTRA_DEVICE", "cuda")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert get_astra_device().type == expected
    h_cuda = client.get("/health").json()
    assert h_cuda["device"] == expected
    assert h_cuda["astra_device_env"] == "cuda"
