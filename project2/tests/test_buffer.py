from fallagent import config
from fallagent.perception import buffer as B


def test_buffer_keeps_only_recent_frames_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNTIME", tmp_path)
    fb = B.FrameBuffer(seconds=8)
    for k in range(200):                          # 20 s at 10 images/s
        fb.add(k / 10, bytes([k % 256]))
    assert len(fb._q) == 81 and fb.snapshot([19.0])[0] == bytes([190])
    assert list(tmp_path.iterdir()) == []         # nothing on disk without an incident
    B.save_incident_media("inc-x", fb.snapshot([18.0, 19.0]))
    assert len(list((tmp_path / "inc-x").iterdir())) == 2
    monkeypatch.setattr(config, "KEEP_INCIDENT_MEDIA", False)
    B.delete_incident_media("inc-x")
    assert not (tmp_path / "inc-x").exists()
