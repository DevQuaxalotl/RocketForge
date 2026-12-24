"""Runs or follows a training run, restarts it after a crash, and reports only what needs attention.

Usage:
  python tools/training/watch_run.py supervise [options] -- <arguments for ForgeConsoleTrainer train>
  python tools/training/watch_run.py attach [--log FILE] [options]
  python tools/training/watch_run.py wait [--timeout-hours H]
  python tools/training/watch_run.py status
  python tools/training/watch_run.py stop

supervise starts the trainer and stays with it; attach follows a run something else started, such as the GUI, and can't restart or stop it.
wait blocks until an event needs attention, prints it and exits, so an agent that runs it in the background is woken only then.

Each watch keeps its state in Logs/watch/<start time>/, and wait, status and stop use the newest one unless --watch names another.
Documentation/Features/UnattendedTraining.md describes the events and the rules.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_FOLDER = REPO_ROOT / "Logs"
WATCH_FOLDER = LOG_FOLDER / "watch"
IS_WINDOWS = os.name == "nt"

POLL_SECONDS = 5.0
STALE_HEARTBEAT_SECONDS = 120.0
HISTORY_SECONDS = 300.0

DEFAULT_RULE_ITERATIONS = 10
NAN_ITERATIONS = 3
MISSING_METRIC_ITERATIONS = 500
FAILED_POLLS_TO_REPORT = 60

RESTART_WINDOW_SECONDS = 6 * 3600.0
MAX_CRASHES_WITHOUT_SAVE = 3
FIRST_RESTART_DELAY_SECONDS = 30.0
MAX_RESTART_DELAY_SECONDS = 600.0

LOW_DISK_BYTES = 10 * 1024**3
USAGE_ERROR_EXIT_CODE = 2

TIMESTEPS_METRIC = "Progress/Total Timesteps"
STATUS_METRICS = [
	"Rewards/Average Step Reward",
	"Policy/Entropy",
	"Policy/KL Divergence",
	"Critic/Loss",
	"Progress/Steps Per Second",
	"Skill/Rating 1v1",
	"Skill/Rating 2v2",
	"Skill/Rating 3v3",
]

METRIC_LINE = re.compile(r"^[ -]*([^:]+): (\S+)$")
RULE_TEXT = re.compile(r"^\s*(.+?)\s*(<=|>=|<|>)\s*(\S+?)(?:\s+for\s+(\d+))?\s*$")
ANSI_CODES = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SAVE_LINE = re.compile(r"^Saving to folder .*?(\d+)\"")
CRASH_LINE = re.compile(r"^=== (std::terminate|Signal \d+|Unhandled exception .*) ===$")
LOG_PROCESS_ID = re.compile(r"-(\d+)\.log$")


class WatchError(Exception):
	"""A problem to print without a traceback."""


# ---------------------------------------------------------------------------
# Reading the run log
# ---------------------------------------------------------------------------


def parse_value(text: str) -> float | None:
	"""Returns a printed metric value, NaN for any spelling of NaN such as MSVC's -nan(ind), or None if it isn't a number."""
	if "nan" in text.lower():
		return math.nan

	try:
		return float(text.replace(",", ""))
	except ValueError:
		return None


class LogParser:
	"""Turns run log text, fed in pieces of any size, into one metrics dictionary per finished iteration."""

	def __init__(self) -> None:
		self.saves = 0
		self.saved_timesteps = 0
		self.other_lines: list[str] = []
		self._partial = ""
		self._metrics: dict[str, float] | None = None

	def feed(self, text: str) -> list[dict[str, float]]:
		lines = (self._partial + text).split("\n")
		self._partial = lines.pop()

		finished = []

		for line in lines:
			line = ANSI_CODES.sub("", line).rstrip()

			if line == "[Training metrics]":
				self._metrics = {}
			elif line == "[Training metrics end]":
				if self._metrics:
					finished.append(self._metrics)
				self._metrics = None
			elif self._metrics is not None:
				self._read_metric(line)
			else:
				self._read_other(line)

		return finished

	def excerpt(self, count: int = 25) -> list[str]:
		"""
		The lines that explain how the run ended: the start of a crash report, or the last lines that aren't metrics.
		A crash report names the error first, and its stack trace can be longer than the excerpt.
		"""
		lines = self.other_lines + [self._partial] if self._partial.strip() else self.other_lines
		reports = [index for index, line in enumerate(lines) if CRASH_LINE.match(line)]
		start = reports[0] if reports else max(len(lines) - count, 0)
		return [line[:400] for line in lines[start : start + count]]

	def _read_metric(self, line: str) -> None:
		match = METRIC_LINE.match(line)
		value = parse_value(match.group(2)) if match else None

		if value is not None:
			self._metrics[match.group(1)] = value

	def _read_other(self, line: str) -> None:
		if line.startswith("Saving to folder"):
			self.saves += 1
			match = SAVE_LINE.match(line)
			self.saved_timesteps = int(match.group(1)) if match else 0

		if line.strip() and not line.startswith("====="):
			self.other_lines.append(line)
			del self.other_lines[:-200]


class LogTail:
	"""
	Reads what was added to a file since the last read.
	The file stays open, so a trainer that prunes old logs can't take away the one being followed.
	"""

	def __init__(self, path: Path, from_end: bool = False) -> None:
		self.path = path
		self._handle = open(path, "rb")

		if from_end:
			self._handle.seek(0, os.SEEK_END)

	def close(self) -> None:
		self._handle.close()

	def read(self) -> str:
		data = self._handle.read()
		return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


# ---------------------------------------------------------------------------
# Rules and restarts
# ---------------------------------------------------------------------------


@dataclass
class Rule:
	"""Fires once when a metric has met a condition for `needed` readings in a row, and again only after it has cleared for as long."""

	metric: str
	operator: str
	limit: float
	needed: int = DEFAULT_RULE_ITERATIONS
	stops_run: bool = False
	seen: bool = False
	_met: int = 0
	_cleared: int = 0
	_fired: bool = False

	@staticmethod
	def parse(text: str, stops_run: bool = False) -> Rule:
		match = RULE_TEXT.match(text)
		limit = parse_value(match.group(3)) if match else None

		if limit is None or not math.isfinite(limit):
			raise WatchError(f"invalid rule {text!r}; write it as \"Policy/Entropy < 0.3 for 20\"")

		needed = int(match.group(4) or DEFAULT_RULE_ITERATIONS)
		return Rule(match.group(1), match.group(2), limit, max(needed, 1), stops_run)

	def __str__(self) -> str:
		return f"{self.metric} {self.operator} {self.limit:g} for {self.needed}"

	def update(self, metrics: dict[str, float]) -> bool:
		"""Counts one iteration and returns whether the rule fires on it. An iteration without the metric changes nothing."""
		value = metrics.get(self.metric)
		if value is None:
			return False

		self.seen = True

		if self._holds(value):
			self._met += 1
			self._cleared = 0
		else:
			self._cleared += 1
			self._met = 0

		if self._cleared >= self.needed:
			self._fired = False

		if self._fired or self._met < self.needed:
			return False

		self._fired = True
		return True

	def _holds(self, value: float) -> bool:
		if self.operator == "<":
			return value < self.limit
		if self.operator == "<=":
			return value <= self.limit
		if self.operator == ">":
			return value > self.limit

		return value >= self.limit


class RestartPolicy:
	"""Decides whether a crashed run is worth starting again."""

	def __init__(self, max_restarts: int) -> None:
		self.max_restarts = max_restarts
		self._restarts: list[float] = []
		self._crashes_without_save = 0

	def after_crash(self, now: float, saved: bool) -> tuple[float | None, str]:
		"""Returns the seconds to wait before a restart and no reason, or None and the reason not to restart."""
		self._crashes_without_save = 0 if saved else self._crashes_without_save + 1
		self._restarts = [when for when in self._restarts if now - when < RESTART_WINDOW_SECONDS]

		if self._crashes_without_save >= MAX_CRASHES_WITHOUT_SAVE:
			return None, f"{MAX_CRASHES_WITHOUT_SAVE} crashes in a row without a save, so a restart makes no progress"

		if len(self._restarts) >= self.max_restarts:
			return None, f"already restarted {len(self._restarts)} times in {RESTART_WINDOW_SECONDS / 3600:g} hours"

		delay = min(FIRST_RESTART_DELAY_SECONDS * 2 ** len(self._restarts), MAX_RESTART_DELAY_SECONDS)
		self._restarts.append(now)
		return delay, ""


def resume_arguments(train_arguments: list[str]) -> list[str]:
	"""
	The arguments that continue a run which has saved.
	With --stage, --new and --from-stage would start another segment;
	without them the trainer continues the newest one, which is this run's.
	"""
	resumed = []
	skip_value = False

	for argument in train_arguments:
		if skip_value:
			skip_value = False
		elif argument == "--from-stage":
			skip_value = True
		elif argument not in ("--new", "--keep-run-id") and not argument.startswith("--from-stage="):
			resumed.append(argument)

	return resumed


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------


def process_is_alive(process_id: int) -> bool:
	if not IS_WINDOWS:
		try:
			os.kill(process_id, 0)
		except ProcessLookupError:
			return False
		except PermissionError:
			return True

		return True

	# os.kill(pid, 0) on Windows sends Ctrl+C instead of testing the process.
	query_limited_information = 0x1000
	still_active = 259
	kernel32 = ctypes.windll.kernel32
	kernel32.OpenProcess.restype = ctypes.c_void_p

	handle = kernel32.OpenProcess(query_limited_information, False, process_id)
	if not handle:
		return False

	exit_code = ctypes.c_ulong()
	kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(exit_code))
	kernel32.CloseHandle(ctypes.c_void_p(handle))
	return exit_code.value == still_active


def request_save_and_stop(process_id: int) -> None:
	"""Asks the trainer to save and stop. Send it only once: a second request ends the trainer without a save."""
	if not IS_WINDOWS:
		os.kill(process_id, signal.SIGINT)
		return

	# A console event reaches only processes on the sender's console, and the trainer has its own hidden one.
	# A helper process joins that console, so this process keeps its own.
	# Joining resets the helper's handlers, so it installs the one that survives its own event afterwards.
	helper = (
		"import ctypes, signal, sys\n"
		"kernel32 = ctypes.windll.kernel32\n"
		"kernel32.FreeConsole()\n"
		"joined = kernel32.AttachConsole(int(sys.argv[1]))\n"
		"ignore = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_ulong)(lambda event: 1)\n"
		"kernel32.SetConsoleCtrlHandler(ignore, 1)\n"
		"sys.exit(0 if joined and kernel32.GenerateConsoleCtrlEvent(signal.CTRL_BREAK_EVENT, 0) else 1)\n"
	)
	result = subprocess.run([sys.executable, "-c", helper, str(process_id)], creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)

	if result.returncode != 0:
		raise WatchError(f"couldn't send the stop request to process {process_id}")


def prepare_unattended_process() -> None:
	"""Keeps Windows awake while this process lives, and stops a crashed trainer from waiting behind an error dialog."""
	if not IS_WINDOWS:
		return

	keep_system_awake = 0x80000000 | 0x00000001
	no_error_dialogs = 0x0001 | 0x0002
	ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(keep_system_awake))
	ctypes.windll.kernel32.SetErrorMode(no_error_dialogs)


def find_trainer() -> Path:
	name = "ForgeConsoleTrainer.exe" if IS_WINDOWS else "ForgeConsoleTrainer"
	folder = "forge" if IS_WINDOWS else "forge-console-linux"
	path = REPO_ROOT / "out" / "build" / folder / name

	if not path.is_file():
		raise WatchError(f"no trainer at {path}; build it, or pass --exe")

	return path


# ---------------------------------------------------------------------------
# Watch state on disk
# ---------------------------------------------------------------------------


class WatchState:
	"""The files a watch shares with wait, status and stop."""

	def __init__(self, folder: Path) -> None:
		self.folder = folder
		self.events_path = folder / "events.jsonl"
		self.history_path = folder / "history.jsonl"
		self.stop_path = folder / "stop"
		self._status_path = folder / "status.json"
		self._seen_path = folder / "seen"

	def write_status(self, status: dict) -> None:
		temporary = self._status_path.with_suffix(".tmp")
		temporary.write_text(json.dumps(status), encoding="utf-8")

		# Windows refuses the replace while a reader has the file open; the next poll writes it again.
		try:
			os.replace(temporary, self._status_path)
		except PermissionError:
			pass

	def read_status(self) -> dict:
		for _ in range(20):
			try:
				return json.loads(self._status_path.read_text(encoding="utf-8"))
			except (FileNotFoundError, PermissionError):
				time.sleep(0.1)

		raise WatchError(f"no readable status in {self.folder}")

	def read_lines(self, path: Path) -> list[dict]:
		if not path.exists():
			return []

		# The last line can still be half written.
		complete = path.read_text(encoding="utf-8").rpartition("\n")[0]
		return [json.loads(line) for line in complete.splitlines()]

	def append(self, path: Path, record: dict) -> None:
		with open(path, "a", encoding="utf-8") as handle:
			handle.write(json.dumps(record) + "\n")

	def unseen_events(self) -> list[dict]:
		seen = int(self._seen_path.read_text()) if self._seen_path.exists() else 0
		return [event for event in self.read_lines(self.events_path) if event["id"] > seen]

	def mark_seen(self, events: list[dict]) -> None:
		if events:
			self._seen_path.write_text(str(events[-1]["id"]))


def newest_watch() -> WatchState:
	folders = sorted(path.parent for path in WATCH_FOLDER.glob("*/status.json"))
	if not folders:
		raise WatchError(f"no watch in {WATCH_FOLDER}; start one with supervise or attach")

	return WatchState(folders[-1])


# ---------------------------------------------------------------------------
# The watcher
# ---------------------------------------------------------------------------


@dataclass
class WatchOptions:
	rules: list[Rule] = field(default_factory=list)
	stall_seconds: float = 20 * 60.0
	restart_on_stall: bool = False
	max_restarts: int = 5
	poll_seconds: float = POLL_SECONDS
	log_folder: Path = LOG_FOLDER


class Watcher:
	"""Follows a run's log, checks it, and records events. Subclasses say how the run is started and how its end is noticed."""

	def __init__(self, state: WatchState, options: WatchOptions) -> None:
		self.state = state
		self.options = options
		self.phase = "starting"
		self.parser = LogParser()
		self.tail: LogTail | None = None

		self._iterations = 0
		self._nan_iterations = 0
		self._latest: dict[str, float] = {}
		self._last_iteration_time = time.time()
		self._last_save: dict[str, float] = {}
		self._event_count = 0
		self._stall_reported = False
		self._disk_reported = False
		self._missing_reported = False
		self._history: list[dict[str, float]] = []
		self._history_started = time.time()

	def run(self) -> None:
		"""Watches until the run is over for good."""
		interrupted = False
		failed_polls = 0
		self.start()

		while self.phase != "ended":
			try:
				# Over days, a file can be locked for a moment or the disk can fill. That must not leave the run unwatched.
				try:
					self.poll()
					self._write_status()
					failed_polls = 0
				except OSError as error:
					failed_polls += 1
					print(f"[watcher] {error}", file=sys.stderr, flush=True)

					if failed_polls == FAILED_POLLS_TO_REPORT:
						self.event("watcher_error", f"{failed_polls} checks in a row failed: {error}", True)

				if self.phase != "ended":
					time.sleep(self.options.poll_seconds)
			except KeyboardInterrupt:
				if interrupted:
					raise

				interrupted = True
				print("Saving and stopping the run; press Ctrl+C again to leave it running unwatched.", flush=True)
				self.state.stop_path.touch()

		self._flush_history()
		self._write_status()

	def start(self) -> None:
		raise NotImplementedError

	def poll(self) -> None:
		raise NotImplementedError

	def on_stop_rule(self, rule: Rule) -> str:
		"""Acts on a stop rule and returns what was done, for the event."""
		raise NotImplementedError

	def event(self, kind: str, summary: str, wakes: bool, details: list[str] | None = None) -> None:
		self._event_count += 1
		self.state.append(
			self.state.events_path,
			{
				"id": self._event_count,
				"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
				"kind": kind,
				"wakes": wakes,
				"summary": summary,
				"details": details or [],
			},
		)
		print(f"[{kind}] {summary}", flush=True)

	def read_log(self) -> None:
		if self.tail is None:
			return

		saves_before = self.parser.saves

		for metrics in self.parser.feed(self.tail.read()):
			self._on_iteration(metrics)

		if self.parser.saves > saves_before:
			self._last_save = {"time": time.time(), "timesteps": self.parser.saved_timesteps}

	def unsaved_work(self) -> str:
		"""Says how much a crash now would lose."""
		if not self._last_save:
			return "nothing saved since the watch started"

		timesteps = self._latest.get(TIMESTEPS_METRIC, 0) - self._last_save["timesteps"]
		hours = (time.time() - self._last_save["time"]) / 3600
		return f"{format_number(max(timesteps, 0))} timesteps since the last save, {hours:.1f} h ago"

	def reset_stall_clock(self) -> None:
		self._last_iteration_time = time.time()
		self._stall_reported = False

	def stalled(self) -> bool:
		return time.time() - self._last_iteration_time > self.options.stall_seconds

	def check_health(self) -> None:
		if self.stalled() and not self._stall_reported:
			self._stall_reported = True
			minutes = self.options.stall_seconds / 60
			summary = f"no finished iteration for {minutes:g} minutes; the process is still running"
			self.event("stalled", summary, True, self.parser.excerpt(10))

		free = shutil.disk_usage(self.state.folder).free
		if free < LOW_DISK_BYTES and not self._disk_reported:
			self._disk_reported = True
			self.event("disk_low", f"only {free / 1024**3:.1f} GB free on the drive with the logs", True)

	def _on_iteration(self, metrics: dict[str, float]) -> None:
		self._iterations += 1
		self._latest.update(metrics)
		self._history.append(metrics)
		self.reset_stall_clock()

		not_finite = sorted(name for name, value in metrics.items() if not math.isfinite(value))
		self._nan_iterations = self._nan_iterations + 1 if not_finite else 0

		if self._nan_iterations == NAN_ITERATIONS:
			self.event("nan", f"{NAN_ITERATIONS} iterations in a row with NaN or infinite metrics: {', '.join(not_finite[:8])}", True)

		for rule in self.options.rules:
			if rule.update(metrics):
				summary = f"{rule} (now {format_number(metrics[rule.metric])})"
				if rule.stops_run:
					summary += "; " + self.on_stop_rule(rule)
				self.event("rule", summary, True)

		missing = [rule.metric for rule in self.options.rules if not rule.seen]
		if missing and self._iterations >= MISSING_METRIC_ITERATIONS and not self._missing_reported:
			self._missing_reported = True
			summary = f"not in the log after {MISSING_METRIC_ITERATIONS} iterations, so their rules can't fire: {', '.join(missing)}"
			self.event("missing_metric", summary, True)

		if time.time() - self._history_started >= HISTORY_SECONDS:
			self._flush_history()

	def _flush_history(self) -> None:
		"""Averages the iterations since the last call into one history row."""
		if not self._history:
			return

		row = {"time": datetime.now().strftime("%m-%d %H:%M")}

		for name in {name for metrics in self._history for name in metrics}:
			values = [metrics[name] for metrics in self._history if name in metrics]
			row[name] = values[-1] if name == TIMESTEPS_METRIC else sum(values) / len(values)

		self.state.append(self.state.history_path, row)
		self._history = []
		self._history_started = time.time()

	def status(self) -> dict:
		return {
			"heartbeat": time.time(),
			"phase": self.phase,
			"iterations": self._iterations,
			"last_iteration": self._last_iteration_time,
			"unsaved": self.unsaved_work(),
			"log": str(self.tail.path) if self.tail else "",
			"rules": [str(rule) + (" (stops the run)" if rule.stops_run else "") for rule in self.options.rules],
			"rule_metrics": [rule.metric for rule in self.options.rules],
			"latest": self._latest,
		}

	def _write_status(self) -> None:
		self.state.write_status(self.status())


class Supervisor(Watcher):
	"""Starts the trainer, and starts it again after a crash."""

	def __init__(self, state: WatchState, options: WatchOptions, trainer: list[str], train_arguments: list[str]) -> None:
		super().__init__(state, options)
		self.restarts = 0
		self._trainer = trainer
		self._arguments = train_arguments
		self._policy = RestartPolicy(options.max_restarts)
		self._process: subprocess.Popen | None = None
		self._output_path = state.folder / "output.log"
		self._restart_time = 0.0
		self._stop_sent = False
		self._killed_for_stall = False

	def start(self) -> None:
		self._launch()
		self.event("started", f"trainer process {self._process.pid}: train {' '.join(self._arguments)}", False)

	def poll(self) -> None:
		stop_requested = self.state.stop_path.exists()

		if self.phase == "restarting":
			if stop_requested:
				self._end("finished", "stopped on request while waiting to restart; the last save is the newest checkpoint")
			elif time.time() >= self._restart_time:
				self._launch()
			return

		# Read the exit code first, so the log read after it holds everything the process wrote.
		exit_code = self._process.poll()

		if self.tail is None:
			self._find_log(exit_code is not None)

		self.read_log()

		if exit_code is not None:
			self._on_exit(exit_code)
			return

		if stop_requested:
			self._send_stop()

		self.check_health()

		if self.stalled() and self.options.restart_on_stall and not self._killed_for_stall:
			self._killed_for_stall = True
			self._process.kill()

	def on_stop_rule(self, rule: Rule) -> str:
		self.state.stop_path.touch()
		return "saving and stopping the run"

	def status(self) -> dict:
		return {**super().status(), "restarts": self.restarts, "process_id": self._process.pid if self._process else 0}

	def _launch(self) -> None:
		self.parser = LogParser()

		if self.tail:
			self.tail.close()

		self.tail = None
		self._killed_for_stall = False
		self.reset_stall_clock()

		environment = {name: value for name, value in os.environ.items() if name != "ROCKETFORGE_DISABLE_RUN_LOG"}

		# The trainer gets its own console or session, so a Ctrl+C meant for this process doesn't reach it.
		options = {"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WINDOWS else {"start_new_session": True}

		with open(self._output_path, "wb") as output:
			self._process = subprocess.Popen(
				[*self._trainer, "train", *self._arguments],
				cwd=REPO_ROOT,
				env=environment,
				stdin=subprocess.DEVNULL,
				stdout=output,
				stderr=subprocess.STDOUT,
				**options,
			)

		self.phase = "running"

	def _find_log(self, exited: bool) -> None:
		"""Follows the run log, which also holds the crash report. A trainer that failed before opening one left only its output."""
		logs = sorted(self.options.log_folder.glob(f"forge-console-*-{self._process.pid}.log"))

		if logs:
			self.tail = LogTail(logs[-1])
		elif exited:
			self.tail = LogTail(self._output_path)

	def _send_stop(self) -> None:
		if self._stop_sent:
			return

		self._stop_sent = True
		self.phase = "stopping"

		try:
			request_save_and_stop(self._process.pid)
		except (WatchError, OSError, subprocess.SubprocessError) as error:
			self.event("stop_failed", str(error), True)

	def _on_exit(self, exit_code: int) -> None:
		saved = self.parser.saves > 0
		excerpt = self.parser.excerpt()

		# The trainer prunes old run logs and a restart replaces output.log, so keep what a later diagnosis needs.
		if exit_code != 0:
			report = self.state.folder / f"failure-{self.restarts + 1}.log"
			report.write_text("\n".join(self.parser.other_lines) + "\n", encoding="utf-8")

		if exit_code == 0:
			reason = "saved and stopped as requested" if self._stop_sent else "the trainer finished with exit code 0"
			self._end("finished", reason, excerpt[-8:])
			return

		problem = f"exit code {exit_code & 0xFFFFFFFF:#x}" if IS_WINDOWS and exit_code not in (1, 2) else f"exit code {exit_code}"
		if self._killed_for_stall:
			problem = "it was stalled and was ended"

		if self._stop_sent:
			self._end("stop_failed", f"the trainer ended while stopping, {problem}; its last save may be missing", excerpt)
			return

		if exit_code == USAGE_ERROR_EXIT_CODE:
			self._end("gave_up", "the trainer rejected its arguments or settings, exit code 2", excerpt)
			return

		delay, refusal = self._policy.after_crash(time.time(), saved)
		if delay is None:
			self._end("gave_up", f"the trainer failed, {problem}; not restarting: {refusal}", excerpt)
			return

		if saved:
			self._arguments = resume_arguments(self._arguments)

		self.restarts += 1
		self.phase = "restarting"
		self._restart_time = time.time() + delay
		summary = f"the trainer failed, {problem}; lost: {self.unsaved_work()}; restart {self.restarts} in {delay:g} s"
		self.event("crashed", summary, False, excerpt)

	def _end(self, kind: str, summary: str, details: list[str] | None = None) -> None:
		self.phase = "ended"
		self.event(kind, summary, True, details)


class Follower(Watcher):
	"""Follows the log of a run that something else started."""

	def __init__(self, state: WatchState, options: WatchOptions, log: Path) -> None:
		super().__init__(state, options)
		match = LOG_PROCESS_ID.search(log.name)
		if not match:
			raise WatchError(f"{log} isn't a run log: its name doesn't end in a process id")

		self._process_id = int(match.group(1))
		self.tail = LogTail(log, from_end=True)

	def start(self) -> None:
		if not process_is_alive(self._process_id):
			raise WatchError(f"process {self._process_id}, which wrote {self.tail.path}, isn't running any more")

		self.phase = "running"
		self.event("started", f"following process {self._process_id} through {self.tail.path}", False)

	def poll(self) -> None:
		alive = process_is_alive(self._process_id)
		self.read_log()

		if alive:
			self.check_health()
			return

		self.phase = "ended"
		self.event("ended", f"process {self._process_id} is gone; the end of its log shows whether it crashed", True, self.parser.excerpt())

	def on_stop_rule(self, rule: Rule) -> str:
		return "can't stop a run this watch didn't start"


# ---------------------------------------------------------------------------
# Output for the reader
# ---------------------------------------------------------------------------


def format_number(value: float) -> str:
	return f"{value:,.0f}" if math.isfinite(value) and abs(value) >= 10000 else f"{value:.4g}"


def format_status(state: WatchState, rows: int = 6, hours: float | None = None) -> str:
	"""
	A short summary of the run with a few evenly spaced history rows. It costs an agent little to read however long the run is.
	hours limits the rows to the most recent ones, since a trend over days hides what changed today.
	"""
	status = state.read_status()
	now = time.time()
	lines = [
		f"phase: {status['phase']}  iterations: {status['iterations']}  restarts: {status.get('restarts', 0)}  "
		f"last iteration: {(now - status['last_iteration']) / 60:.1f} min ago",
		f"timesteps: {format_number(status['latest'].get(TIMESTEPS_METRIC, 0))}",
		f"unsaved: {status['unsaved']}",
		f"log: {status['log']}",
	]

	if status["phase"] != "ended" and now - status["heartbeat"] > STALE_HEARTBEAT_SECONDS:
		lines.append("WARNING: the watcher has stopped updating; the run may be unwatched")

	lines += [f"rule: {rule}" for rule in status["rules"]]

	history = state.read_lines(state.history_path)
	if hours is not None:
		history = history[-max(round(hours * 3600 / HISTORY_SECONDS), 1) :]

	if len(history) > rows:
		history = [history[round(index * (len(history) - 1) / (rows - 1))] for index in range(rows)]

	names = list(dict.fromkeys(STATUS_METRICS + status["rule_metrics"]))
	for name in names:
		if name in status["latest"]:
			trend = " ".join(format_number(row[name]) if name in row else "-" for row in history)
			lines.append(f"{name}: {trend} | now {format_number(status['latest'][name])}")

	if history:
		lines.append(f"trend rows, {HISTORY_SECONDS / 60:g}-minute means at: {', '.join(row['time'] for row in history)}")

	return "\n".join(lines)


def format_events(events: list[dict]) -> str:
	lines = []

	for event in events:
		lines.append(f"{event['time']} [{event['kind']}] {event['summary']}")
		if event["wakes"] or event["kind"] == "crashed":
			lines += [f"    {line}" for line in event["details"]]

	return "\n".join(lines)


def wait_for_event(state: WatchState, timeout_seconds: float | None, poll_seconds: float = POLL_SECONDS) -> int:
	"""Blocks until an event needs attention, the watch ends or stops responding, or the timeout passes, and prints what happened."""
	started = time.time()
	stale_checks = 0

	while True:
		# Read the status first: a watch that has ended has already written its last event.
		status = state.read_status()
		events = state.unseen_events()

		if any(event["wakes"] for event in events):
			print(format_events(events))
			state.mark_seen(events)
			return 0

		if status["phase"] == "ended":
			print("The watch has ended and every event was already reported.")
			return 0

		# One stale reading can be the computer waking from sleep, before the watcher's next poll.
		stale = time.time() - status["heartbeat"] > STALE_HEARTBEAT_SECONDS
		stale_checks = stale_checks + 1 if stale else 0

		if stale_checks >= 5:
			process_id = status.get("process_id", 0)
			alive = bool(process_id) and process_is_alive(process_id)
			print(f"The watcher has stopped responding. Trainer process {process_id} is {'still running' if alive else 'not running'}.")
			return 1

		if timeout_seconds is not None and time.time() - started >= timeout_seconds:
			print("Nothing needed attention.")
			if events:
				print(format_events(events))
				state.mark_seen(events)
			print(format_status(state))
			return 0

		time.sleep(poll_seconds)


def request_stop(state: WatchState, timeout_seconds: float = 100.0) -> int:
	status = state.read_status()

	if status["phase"] == "ended":
		print("The run has already ended.")
		return 0

	if "process_id" not in status:
		raise WatchError("this watch only follows the run; stop it in the program that started it")

	state.stop_path.touch()
	deadline = time.time() + timeout_seconds

	while time.time() < deadline:
		if state.read_status()["phase"] == "ended":
			print(format_events(state.read_lines(state.events_path)[-1:]))
			return 0

		time.sleep(1)

	print("The run is still saving; wait reports when it has stopped.")
	return 0


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def make_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Runs or follows a training run and reports only what needs attention.")
	commands = parser.add_subparsers(dest="command", required=True)

	watching = argparse.ArgumentParser(add_help=False)
	watching.add_argument(
		"--rule", action="append", default=[], metavar="TEXT", help='report when it holds, such as "Policy/Entropy < 0.3 for 20" iterations'
	)
	watching.add_argument(
		"--stall-minutes", type=float, default=20, help="report a run with no finished iteration for this long (default: 20)"
	)

	supervise = commands.add_parser("supervise", parents=[watching], help="start a run and restart it after a crash")
	supervise.add_argument("--stop-rule", action="append", default=[], metavar="TEXT", help="like --rule, but also save and stop the run")
	supervise.add_argument("--max-restarts", type=int, default=5, help="restarts allowed in any 6 hours (default: 5)")
	supervise.add_argument("--restart-on-stall", action="store_true", help="end and restart a stalled run, losing what it hasn't saved")
	supervise.add_argument("--exe", type=Path, help="the trainer to run (default: this checkout's build)")
	supervise.add_argument("train_arguments", nargs="*", metavar="-- TRAIN_ARGUMENTS", help="arguments for ForgeConsoleTrainer train")

	attach = commands.add_parser("attach", parents=[watching], help="follow a run that something else started")
	attach.add_argument("--log", type=Path, help="its run log (default: the newest in Logs)")

	reading = argparse.ArgumentParser(add_help=False)
	reading.add_argument("--watch", type=Path, help="the watch's folder (default: the newest)")

	wait = commands.add_parser("wait", parents=[reading], help="block until something needs attention")
	wait.add_argument("--timeout-hours", type=float, help="report the status after this long even if nothing happened")
	status = commands.add_parser("status", parents=[reading], help="print a short summary with trends")
	status.add_argument("--hours", type=float, help="show the trend of only this many recent hours of training")
	commands.add_parser("stop", parents=[reading], help="save and stop a supervised run")

	return parser


def newest_log() -> Path:
	logs = sorted(LOG_FOLDER.glob("forge-*.log"), key=lambda path: path.stat().st_mtime)
	if not logs:
		raise WatchError(f"no run logs in {LOG_FOLDER}")

	return logs[-1]


def run_command(arguments: argparse.Namespace) -> int:
	if arguments.command in ("wait", "status", "stop"):
		state = WatchState(arguments.watch) if arguments.watch else newest_watch()

		if arguments.command == "wait":
			return wait_for_event(state, arguments.timeout_hours * 3600 if arguments.timeout_hours is not None else None)

		if arguments.command == "stop":
			return request_stop(state)

		print(format_status(state, hours=arguments.hours))
		return 0

	options = WatchOptions(rules=[Rule.parse(text) for text in arguments.rule], stall_seconds=arguments.stall_minutes * 60)
	state = WatchState(WATCH_FOLDER / datetime.now().strftime("%Y%m%d-%H%M%S"))

	if arguments.command == "supervise":
		options.rules += [Rule.parse(text, stops_run=True) for text in arguments.stop_rule]
		options.max_restarts = arguments.max_restarts
		options.restart_on_stall = arguments.restart_on_stall
		watcher = Supervisor(state, options, [str(arguments.exe or find_trainer())], arguments.train_arguments)
	else:
		watcher = Follower(state, options, arguments.log or newest_log())

	state.folder.mkdir(parents=True)
	print(f"watch: {state.folder}", flush=True)
	prepare_unattended_process()
	watcher.run()
	return 0


def main() -> int:
	try:
		return run_command(make_parser().parse_args())
	except WatchError as error:
		print(f"watch_run: {error}", file=sys.stderr)
		return 1


if __name__ == "__main__":
	sys.exit(main())
