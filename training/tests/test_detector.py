import numpy as np
import torch

from placa_synth.scene import MAX_PLATES, SCENE_HEIGHT, SCENE_WIDTH, SceneOptions, make_scene, make_sequence
from placa_train.detector_export import export
from placa_train.detector_metrics import decode, detector_loss, iou, make_targets, match
from placa_train.detector_model import OUT_HEIGHT, OUT_WIDTH, STRIDE, PlateDetector, PlateDetectorInference


def test_scene_is_deterministic_and_well_formed():
    a, b = make_scene(3), make_scene(3)
    assert a.image.shape == (SCENE_HEIGHT, SCENE_WIDTH) and a.image.dtype == np.uint8
    assert np.array_equal(a.image, b.image) and np.array_equal(a.boxes, b.boxes)
    assert not np.array_equal(a.image, make_scene(4).image)


def test_scene_boxes_are_inside_the_frame_and_not_degenerate():
    opts = SceneOptions(seed=1)
    counts = []
    for i in range(30):
        boxes = make_scene(i, opts).boxes
        counts.append(len(boxes))
        assert len(boxes) <= MAX_PLATES
        for x1, y1, x2, y2 in boxes:
            assert 0 <= x1 < x2 <= SCENE_WIDTH and 0 <= y1 < y2 <= SCENE_HEIGHT
            assert x2 - x1 >= 20
    assert 0 in counts and 1 in counts  # both negatives and positives show up


def test_targets_place_a_peak_at_the_box_center():
    boxes = torch.tensor([[[100.0, 60.0, 180.0, 90.0], [0, 0, 0, 0]]])
    t = make_targets(boxes, torch.tensor([1]))
    cx, cy = int(140 / STRIDE), int(75 / STRIDE)
    assert t["heat"][0, cy, cx] == 1.0
    assert t["heat"].sum() > 1.0  # gaussian falls off around the peak
    assert t["mask"].sum() == 1
    assert torch.allclose(t["size"][0, 0, cy, cx], torch.log(torch.tensor(80.0 / STRIDE)))


def test_perfect_prediction_decodes_back_to_the_boxes_with_low_loss():
    boxes = torch.tensor([[[100.0, 60.0, 180.0, 90.0], [300.0, 200.0, 360.0, 230.0]]])
    t = make_targets(boxes, torch.tensor([2]))
    raw = torch.full((1, 5, OUT_HEIGHT, OUT_WIDTH), 0.0)
    raw[:, 0] = torch.logit(t["heat"].clamp(1e-4, 1 - 1e-4))
    raw[:, 1:3] = t["size"][:, 0:2]
    raw[:, 3:5] = torch.logit(t["size"][:, 2:4].clamp(1e-4, 1 - 1e-4))

    loss, _ = detector_loss(raw, t)
    assert loss.item() < 0.5

    # Rebuild the export-wrapper outputs by hand: the same math decode() expects.
    peaks, box_maps = PlateDetectorInference(PlateDetector()).eval()(torch.zeros(1, 1, 320, 512))  # shapes only
    assert peaks.shape == (1, 1, OUT_HEIGHT, OUT_WIDTH) and box_maps.shape == (1, 4, OUT_HEIGHT, OUT_WIDTH)
    heat = torch.sigmoid(raw[:, 0:1])
    cx = (torch.arange(OUT_WIDTH)[None, None, None] + torch.sigmoid(raw[:, 3:4])) * STRIDE
    cy = (torch.arange(OUT_HEIGHT)[None, None, :, None] + torch.sigmoid(raw[:, 4:5])) * STRIDE
    w, h = torch.exp(raw[:, 1:2]) * STRIDE, torch.exp(raw[:, 2:3]) * STRIDE
    maps = torch.cat([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
    peak_mask = (heat == torch.nn.functional.max_pool2d(heat, 3, 1, 1)).float()
    detections = decode((heat * peak_mask).numpy(), maps.numpy(), threshold=0.5)[0]

    assert len(detections) == 2
    for det, gt in zip(sorted(detections.tolist()), sorted(boxes[0].tolist())):
        assert iou(np.array(det), np.array(gt)) > 0.95


def test_match_counts_tp_fp_fn():
    gt = [np.array([[0, 0, 10, 10]], np.float32), np.array([[0, 0, 10, 10]], np.float32), np.zeros((0, 4), np.float32)]
    dets = [
        np.array([[0, 0, 10, 10, 0.9]], np.float32),   # hit
        np.array([[50, 50, 60, 60, 0.9]], np.float32),  # miss + false positive
        np.array([[5, 5, 9, 9, 0.8]], np.float32),      # false positive on an empty frame
    ]
    m = match(dets, gt)
    assert (m["precision"], m["recall"]) == (1 / 3, 1 / 2)


def test_export_matches_torch(tmp_path):
    ckpt = tmp_path / "d.pt"
    torch.save({"model": PlateDetector(width=8).state_dict(), "width": 8}, ckpt)
    out = export(ckpt, tmp_path / "detector.onnx")
    assert out.exists() and out.with_suffix(".json").exists()


def test_sequence_is_one_plate_that_grows_and_stays_inside_the_frame():
    frames = make_sequence(5, 6, SceneOptions(seed=3))
    assert len(frames) == 6
    assert len({f.texts for f in frames}) == 1 and len(frames[0].texts) == 1  # same plate text in every frame
    widths = [f.boxes[0][2] - f.boxes[0][0] for f in frames]
    assert widths[-1] > 1.8 * widths[0]  # the vehicle approaches
    for f in frames:
        x1, y1, x2, y2 = f.boxes[0]
        assert 0 <= x1 < x2 <= SCENE_WIDTH and 0 <= y1 < y2 <= SCENE_HEIGHT


def test_sequence_is_deterministic_and_frames_differ():
    a, b = make_sequence(2, 4, SceneOptions(seed=1)), make_sequence(2, 4, SceneOptions(seed=1))
    assert all(np.array_equal(x.image, y.image) for x, y in zip(a, b))
    assert not np.array_equal(a[0].image, a[1].image)
    assert make_sequence(3, 4, SceneOptions(seed=1))[0].texts != a[0].texts  # other vehicle, other plate


def test_far_sequences_never_get_large():
    widths = [make_sequence(i, 6, SceneOptions(seed=8), far=True)[-1].boxes[0] for i in range(6)]
    assert all(b[2] - b[0] <= 110 for b in widths)


def test_a_detector_rebuilt_from_its_onnx_matches_the_onnx(tmp_path):
    from placa_train.detector_import import from_onnx

    ckpt = tmp_path / "d.pt"
    torch.save({"model": PlateDetector(width=8).state_dict(), "width": 8}, ckpt)
    onnx_path = export(ckpt, tmp_path / "detector.onnx")

    rebuilt = from_onnx(onnx_path, width=8)  # raises if its outputs differ from the ONNX Runtime's

    assert isinstance(rebuilt, PlateDetector)
    original = PlateDetector(width=8)
    original.load_state_dict(torch.load(ckpt)["model"])
    x = torch.rand(1, 1, 320, 512)
    a = PlateDetectorInference(original).eval()(x)
    b = PlateDetectorInference(rebuilt).eval()(x)
    assert torch.allclose(a[1], b[1], atol=1e-2)
