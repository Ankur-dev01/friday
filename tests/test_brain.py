import threading

from friday.brain import Brain, CloudUnavailable, ThinkFilter, match_reflex
from friday.config import Config


def test_reflexes():
    assert match_reflex("What time is it?").command == "time"
    assert match_reflex("Hey Friday, stop.").command == "stop"
    assert match_reflex("what's the date today").command == "date"
    assert match_reflex("go offline").command == "offline_on"
    assert match_reflex("go to sleep").command == "mute"
    assert match_reflex("what time is my flight tomorrow") is None
    assert match_reflex("tell me a joke") is None


def test_think_filter_across_chunks():
    f = ThinkFilter()
    out = "".join(f.push(p) for p in ["<thi", "nk>secret ", "stuff</th", "ink>Hello", " there <", "b"])
    out += f.flush()
    assert out == "Hello there <b"


def _brain(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    cfg = Config()
    cfg.brain.preload_local = False
    return Brain(cfg)


def test_cloud_used_when_available(monkeypatch):
    b = _brain(monkeypatch)
    monkeypatch.setattr(b.cloud, "stream", lambda m, c: iter(["Hi ", "Ankur!"]))
    assert "".join(b.stream("hello", threading.Event())) == "Hi Ankur!"
    assert b.last_lane == "cloud"


def test_falls_back_to_local(monkeypatch):
    b = _brain(monkeypatch)

    def fail(m, c):
        raise CloudUnavailable("offline")
        yield

    monkeypatch.setattr(b.cloud, "stream", fail)
    monkeypatch.setattr(b.local, "stream", lambda m, c: iter(["<think>\n\n</think>", "Local ", "here."]))
    assert "".join(b.stream("hello", threading.Event())).strip() == "Local here."
    assert b.last_lane == "local"


def test_offline_mode_skips_cloud(monkeypatch):
    b = _brain(monkeypatch)
    b.offline_only = True
    monkeypatch.setattr(b.cloud, "stream", lambda m, c: (_ for _ in ()).throw(AssertionError("cloud used")))
    monkeypatch.setattr(b.local, "stream", lambda m, c: iter(["ok"]))
    assert "".join(b.stream("hello", threading.Event())) == "ok"


def test_history_is_trimmed(monkeypatch):
    b = _brain(monkeypatch)
    for i in range(20):
        b.remember(f"q{i}", f"a{i}")
    assert len(b.history) == 2 * b.cfg.brain.history_turns
    assert b.history[-1]["content"] == "a19"
