from friday import config


def test_toml_override(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('user_name = "A"\n[voice]\nspeaker = "bm_george"\n[brain]\noffline_only = true\n')
    cfg = config.load(p)
    assert cfg.user_name == "A"
    assert cfg.voice.speaker == "bm_george"
    assert cfg.brain.offline_only is True
    assert cfg.ears.end_silence_s == 0.45
