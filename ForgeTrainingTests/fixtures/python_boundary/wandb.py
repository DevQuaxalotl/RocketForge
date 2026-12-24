"""Local SDK stand-in for the embedded metrics boundary test."""

import _thread
import os

original_interrupt = _thread.interrupt_main
_active = None
# The SDK's helper process, which outlives a finished run.
_helper_running = False
_start_failed = False
# The last timestep the run had received when training stopped.
RESUMED_TIMESTEP = 1000


class Run:
    id = "fixture-run"
    failed_sends = 0

    def __init__(self, summary):
        self.reports = 0
        self.step_metrics = {}
        self.summary = summary

    def define_metric(self, name, step_metric=None):
        self.step_metrics[name] = step_metric

    def log(self, metrics):
        # Every metric plots against timesteps; the local-only and debug metrics never arrive.
        assert self.step_metrics == {"Progress/Total Timesteps": None, "*": "Progress/Total Timesteps"}
        if metrics == {"Test/Helper Gone": 1}:
            Run.failed_sends += 1
            assert Run.failed_sends == 1
            raise BrokenPipeError("fixture helper is gone")
        if "Progress/Total Timesteps" in metrics:
            print(f"fixture logged timestep {metrics['Progress/Total Timesteps']:.0f}")
            return
        assert metrics == {"Skill/Rating 1v1": 42}
        self.reports += 1
        if self.reports == 2:
            raise KeyboardInterrupt

    def finish(self):
        global _active
        _active = None


def init(*, project, group, name, **options):
    global _active, _helper_running, _start_failed
    assert _active is None and not _helper_running
    # Without a limit, a lost connection at the end of a stage would hold up the next one.
    assert float(os.environ["WANDB_FINISH_TIMEOUT"]) > 0
    _helper_running = True
    if name == "fail-to-start":
        _start_failed = True
        raise RuntimeError("fixture login failure")
    assert (project, group, name) == ("project", "group", "test")
    assert options in ({}, {"id": Run.id, "resume": "allow"})
    if hasattr(init, "started"):
        assert options == {"id": Run.id, "resume": "allow"}
    init.started = True
    _active = Run({"Progress/Total Timesteps": RESUMED_TIMESTEP} if options else {})
    return _active


def teardown():
    global _helper_running, _start_failed
    assert _active is None
    _helper_running = False

    # The SDK exits with the helper's own code when the helper failed.
    if _start_failed:
        _start_failed = False
        raise SystemExit(2)
