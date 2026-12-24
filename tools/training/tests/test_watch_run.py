import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import watch_run

# Stands in for ForgeConsoleTrainer: writes a run log named after its own process id, then ends the way the test asks.
FAKE_TRAINER = '''
import json, os, signal, sys, time
from pathlib import Path

folder, plan_file = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads(plan_file.read_text())
step = plan.pop(0)
plan_file.write_text(json.dumps(plan))
with open(folder / "arguments.txt", "a") as handle:
	handle.write(" ".join(sys.argv[3:]) + "\\n")

if step.get("usage_error"):
	print("train: unknown stage")
	sys.exit(2)

stopped = []
signal.signal(signal.SIGBREAK if os.name == "nt" else signal.SIGINT, lambda *_: stopped.append(1))

with open(folder / f"forge-console-20260101-000000-{os.getpid()}.log", "w") as log:
	for entropy in step.get("entropy", []):
		log.write(f"[Training metrics]\\nPolicy/Entropy: {entropy}\\n[Training metrics end]\\n")
	if step.get("save"):
		log.write('Saving to folder "x"...\\n')
	log.flush()
	while step.get("until_stopped") and not stopped:
		time.sleep(0.05)
	log.write(step.get("last_line", "") + "\\n")
sys.exit(step["exit"])
'''


def metrics_block(**metrics):
	lines = "".join(f"{name}: {value}\n" for name, value in metrics.items())
	return f"[Training metrics]\n{lines}[Training metrics end]\n"


def make_supervisor(tmp_path, monkeypatch, plan, arguments=(), **options):
	monkeypatch.setattr(watch_run, "FIRST_RESTART_DELAY_SECONDS", 0.0)

	script = tmp_path / "trainer.py"
	script.write_text(FAKE_TRAINER)
	plan_file = tmp_path / "plan.json"
	plan_file.write_text(json.dumps(plan))

	state = watch_run.WatchState(tmp_path / "watch")
	state.folder.mkdir()
	settings = watch_run.WatchOptions(poll_seconds=0.05, log_folder=tmp_path, **options)
	trainer = [sys.executable, str(script), str(tmp_path), str(plan_file)]
	return watch_run.Supervisor(state, settings, trainer, list(arguments))


def event_kinds(supervisor):
	return [event["kind"] for event in supervisor.state.read_lines(supervisor.state.events_path)]


def test_parser_reads_blocks_split_across_reads():
	text = (
		"=====\n[Training metrics]\nPolicy/KL Divergence: 5.487830e-04\n - Timing/Env Step Time: 0.04\n\n"
		"Progress/Total Timesteps: 9,000,486,332\n[Training metrics end]\n"
	)
	parser = watch_run.LogParser()

	finished = [metrics for character in text for metrics in parser.feed(character)]

	assert finished == [{"Policy/KL Divergence": 5.48783e-04, "Timing/Env Step Time": 0.04, "Progress/Total Timesteps": 9000486332}]


@pytest.mark.parametrize("text", ["nan", "-nan", "-nan(ind)", "NaN"])
def test_every_spelling_of_nan_is_nan(text):
	assert math.isnan(watch_run.parse_value(text))


def test_excerpt_leaves_out_metrics_and_colour_codes():
	parser = watch_run.LogParser()
	parser.feed(metrics_block(Loss=1) + "\n\x1b[34mwandb\x1b[0m: syncing\nActive exception: out of mem")

	assert parser.excerpt() == ["wandb: syncing", "Active exception: out of mem"]


def test_excerpt_starts_at_the_error_of_a_long_crash_report():
	parser = watch_run.LogParser()
	frames = "".join(f"  #{index} 0x0 frame\n" for index in range(62))
	parser.feed("Setting up\n\n=== std::terminate ===\nActive exception: CUDA out of memory\nStack trace:\n" + frames)

	excerpt = parser.excerpt()

	assert excerpt[:2] == ["=== std::terminate ===", "Active exception: CUDA out of memory"]
	assert len(excerpt) == 25


def test_watcher_survives_failed_checks(tmp_path, monkeypatch):
	monkeypatch.setattr(watch_run, "FAILED_POLLS_TO_REPORT", 2)
	supervisor = make_supervisor(tmp_path, monkeypatch, [{"exit": 0}])
	poll, failures = supervisor.poll, [OSError("disk full")] * 3

	def flaky_poll():
		if failures:
			raise failures.pop()
		poll()

	monkeypatch.setattr(supervisor, "poll", flaky_poll)
	supervisor.run()

	assert event_kinds(supervisor) == ["started", "watcher_error", "finished"]


def test_parser_reads_the_timesteps_of_a_save():
	parser = watch_run.LogParser()
	parser.feed('Saving to folder "D:\\\\Models\\\\v1.02_a\\\\temp_checkpoints\\\\2614560"...\n > Done.\n')

	assert (parser.saves, parser.saved_timesteps) == (1, 2614560)


def test_rule_fires_once_until_it_clears():
	rule = watch_run.Rule.parse("Policy/Entropy < 0.3 for 2")
	readings = [0.2, 0.5, 0.2, 0.2, 0.2, 0.5, 0.2, 0.2, 0.5, 0.5, 0.2, 0.2]

	fired = [index for index, value in enumerate(readings) if rule.update({"Policy/Entropy": value})]

	assert fired == [3, 11]


def test_rule_ignores_iterations_without_its_metric():
	rule = watch_run.Rule.parse("Skill/Rating 1v1 >= 1,500 for 2")

	assert [rule.update(metrics) for metrics in ({"Skill/Rating 1v1": 1600}, {}, {"Skill/Rating 1v1": 1500})] == [False, False, True]


@pytest.mark.parametrize("text", ["Policy/Entropy", "Policy/Entropy < low", "< 3", "Policy/Entropy < nan"])
def test_invalid_rule_is_refused(text):
	with pytest.raises(watch_run.WatchError):
		watch_run.Rule.parse(text)


def test_restart_policy_limits():
	policy = watch_run.RestartPolicy(max_restarts=2)
	assert [policy.after_crash(now, saved=True)[0] for now in (0, 10, 20)] == [30, 60, None]
	assert policy.after_crash(watch_run.RESTART_WINDOW_SECONDS + 30, saved=True)[0] == 30

	policy = watch_run.RestartPolicy(max_restarts=100)
	assert [policy.after_crash(0, saved)[0] is None for saved in (False, False, True, False, False, False)] == [False] * 5 + [True]


def test_resume_arguments_drop_what_starts_another_segment():
	arguments = ["--agent", "a", "--stage", "s", "--from-stage", "t", "--keep-run-id", "--no-metrics"]

	assert watch_run.resume_arguments(arguments) == ["--agent", "a", "--stage", "s", "--no-metrics"]
	assert watch_run.resume_arguments(["--stage", "s", "--new"]) == ["--stage", "s"]


def test_supervisor_resumes_after_a_crash(tmp_path, monkeypatch):
	plan = [{"entropy": [1], "save": True, "last_line": "=== Signal 11 ===", "exit": 3}, {"entropy": [1], "exit": 0}]
	supervisor = make_supervisor(tmp_path, monkeypatch, plan, ["--stage", "s", "--new"])

	supervisor.run()

	assert event_kinds(supervisor) == ["started", "crashed", "finished"]
	assert supervisor.state.read_lines(supervisor.state.events_path)[1]["details"][-1] == "=== Signal 11 ==="
	assert (tmp_path / "arguments.txt").read_text().splitlines() == ["train --stage s --new", "train --stage s"]


def test_supervisor_keeps_new_until_the_run_has_saved(tmp_path, monkeypatch):
	supervisor = make_supervisor(tmp_path, monkeypatch, [{"exit": 1}, {"exit": 1}, {"exit": 1}], ["--stage", "s", "--new"])

	supervisor.run()

	assert event_kinds(supervisor) == ["started", "crashed", "crashed", "gave_up"]
	assert (tmp_path / "arguments.txt").read_text().splitlines() == ["train --stage s --new"] * 3


def test_supervisor_does_not_retry_a_usage_error(tmp_path, monkeypatch):
	supervisor = make_supervisor(tmp_path, monkeypatch, [{"usage_error": True}])

	supervisor.run()

	last = supervisor.state.read_lines(supervisor.state.events_path)[-1]
	assert (last["kind"], last["details"]) == ("gave_up", ["train: unknown stage"])


def test_stop_rule_saves_and_stops(tmp_path, monkeypatch):
	rule = watch_run.Rule.parse("Policy/Entropy < 0.3 for 2", stops_run=True)
	plan = [{"entropy": [1, 0.1, 0.1], "until_stopped": True, "exit": 0}]
	supervisor = make_supervisor(tmp_path, monkeypatch, plan, rules=[rule])

	supervisor.run()

	assert event_kinds(supervisor) == ["started", "rule", "finished"]


def test_stalled_run_is_ended_and_restarted_only_when_asked(tmp_path, monkeypatch):
	plan = [{"entropy": [1], "save": True, "until_stopped": True, "exit": 0}, {"exit": 0}]
	supervisor = make_supervisor(tmp_path, monkeypatch, plan, stall_seconds=1.5, restart_on_stall=True)

	supervisor.run()

	assert event_kinds(supervisor) == ["started", "stalled", "crashed", "finished"]


def test_nan_metrics_are_reported_once(tmp_path, monkeypatch):
	supervisor = make_supervisor(tmp_path, monkeypatch, [{"entropy": ["-nan(ind)"] * 6, "exit": 0}])

	supervisor.run()

	assert event_kinds(supervisor) == ["started", "nan", "finished"]


def test_wait_reports_each_event_once(tmp_path, monkeypatch, capsys):
	supervisor = make_supervisor(tmp_path, monkeypatch, [{"entropy": [1], "until_stopped": True, "exit": 0}])
	thread = threading.Thread(target=supervisor.run)
	thread.start()

	while not (supervisor.state.folder / "status.json").exists():
		time.sleep(0.05)

	assert watch_run.wait_for_event(supervisor.state, timeout_seconds=0.2, poll_seconds=0.05) == 0
	assert "Nothing needed attention" in capsys.readouterr().out

	assert watch_run.request_stop(supervisor.state) == 0
	thread.join()
	capsys.readouterr()

	watch_run.wait_for_event(supervisor.state, timeout_seconds=None)
	assert "[finished] saved and stopped as requested" in capsys.readouterr().out

	watch_run.wait_for_event(supervisor.state, timeout_seconds=None)
	assert "already reported" in capsys.readouterr().out


def test_follower_reports_the_end_of_a_run_it_did_not_start(tmp_path):
	script = "import sys, time; time.sleep(1.5)"
	process = subprocess.Popen([sys.executable, "-c", script])
	log = tmp_path / f"forge-gui-20260101-000000-{process.pid}.log"
	log.write_text(metrics_block(Loss=5))

	state = watch_run.WatchState(tmp_path / "watch")
	state.folder.mkdir()
	rule = watch_run.Rule.parse("Loss > 3 for 1")
	follower = watch_run.Follower(state, watch_run.WatchOptions(rules=[rule], poll_seconds=0.05), log)

	with open(log, "a") as handle:
		handle.write(metrics_block(Loss=4) + "=== std::terminate ===\n")

	follower.run()
	process.wait()

	events = state.read_lines(state.events_path)
	assert [event["kind"] for event in events] == ["started", "rule", "ended"]
	assert events[1]["summary"] == "Loss > 3 for 1 (now 4)"
	assert events[2]["details"] == ["=== std::terminate ==="]
