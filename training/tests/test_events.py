import csv

from placa_train.events import build, group, seconds

COLUMNS = ["image_path", "plate", "split", "kept", "camera", "day", "time", "plate_hint", "hint_format", "width", "height"]


def frame(name, hint, day, time, camera="192.168.0.10", split="test"):
    return {"image_path": name, "plate": hint, "split": split, "kept": "1", "camera": camera, "day": day, "time": time,
            "plate_hint": hint, "hint_format": "mercosul", "width": "1280", "height": "720"}


def test_seconds_parses_the_clock():
    assert seconds("00:00:01") == 1 and seconds("18:12:47") == 18 * 3600 + 12 * 60 + 47


def test_group_splits_an_event_at_long_gaps_and_keeps_names_and_days_apart():
    frames = [frame("a", "ABC1D23", "d1", "10:00:00"), frame("b", "ABC1D23", "d1", "10:00:30", "192.168.0.12"),
              frame("c", "ABC1D23", "d1", "10:05:00"),                    # 4.5 minutes later: a new event
              frame("d", "ABC1D23", "d2", "10:00:10"),                    # another day
              frame("e", "XYZ9876", "d1", "10:00:05")]                    # another vehicle at the same time

    events = group(frames, gap=120)

    assert sorted(len(e) for e in events) == [1, 1, 1, 2]
    assert [r["image_path"] for e in events for r in e if len(e) == 2] == ["a", "b"]


def test_frames_of_an_event_are_ordered_by_time_then_camera():
    frames = [frame("late", "ABC1D23", "d", "10:00:20"), frame("camB", "ABC1D23", "d", "10:00:05", "192.168.0.12"),
              frame("camA", "ABC1D23", "d", "10:00:05", "192.168.0.10")]

    [event] = group(frames)

    assert [r["image_path"] for r in event] == ["camA", "camB", "late"]


def test_build_writes_events_with_at_least_the_minimum_frames(tmp_path):
    rows = [frame("a", "ABC1D23", "d", "10:00:00"), frame("b", "ABC1D23", "d", "10:00:10", "192.168.0.11"),
            frame("c", "XYZ9876", "d", "11:00:00"),                        # a lone frame: no voting information
            frame("t", "TRA1N23", "d", "09:00:00", split="train")]
    with (tmp_path / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    result = build(tmp_path, "test")

    assert (result["events"], result["frames"], result["plates"]) == (1, 2, 1)
    written = list(csv.DictReader(result["path"].open(encoding="utf-8")))
    assert [(r["image_path"], r["sequence"], r["frame"]) for r in written] == [("a", "0", "0"), ("b", "0", "1")]
    assert build(tmp_path, "test", min_frames=1)["events"] == 2
