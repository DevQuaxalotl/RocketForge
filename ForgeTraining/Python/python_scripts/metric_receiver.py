import _thread
import os
import site
import sys

TIMESTEP_METRIC = "Progress/Total Timesteps"
# The next stage waits for this run's last upload, which without a limit never ends while the connection is down.
FINISH_TIMEOUT_SECONDS = 120

wandb_run = None
stop_requested = False
_interrupt_handlers = []
# The last timestep a resumed run already has, until training passes it.
_resumed_timestep = None
_max_repeated_timesteps = 0


def _record_stop_request(*args, **kwargs):
    global stop_requested
    if not stop_requested:
        print("wandb: stop requested from the website.")
    stop_requested = True


def _intercept_stop_signal():
    # SDK versions signal a web stop through either module. The trainer polls that request at iteration boundaries.
    modules = [_thread]
    try:
        from wandb.sdk.lib import interrupt
        if hasattr(interrupt, "interrupt_main"):
            modules.append(interrupt)
    except ImportError:
        pass

    for module in modules:
        _interrupt_handlers.append((module, module.interrupt_main))
        module.interrupt_main = _record_stop_request


def _restore_stop_signal():
    for module, original in reversed(_interrupt_handlers):
        if module.interrupt_main is _record_stop_request:
            module.interrupt_main = original
    _interrupt_handlers.clear()


def _last_logged_timestep():
    timestep = wandb_run.summary.get(TIMESTEP_METRIC)
    return timestep if isinstance(timestep, (int, float)) else None


def _already_logged(metrics):
    """Whether the resumed run has this timestep, as it does when training repeats the steps after its last save."""
    global _resumed_timestep
    timestep = metrics.get(TIMESTEP_METRIC)
    if _resumed_timestep is None or timestep is None:
        return False

    repeated = _resumed_timestep - timestep
    if 0 <= repeated <= _max_repeated_timesteps:
        return True

    if repeated > 0:
        print(
            f"wandb: training goes back to {int(timestep):,} timesteps, but this run already has metrics up to "
            f"{int(_resumed_timestep):,}, so its charts will show both."
        )

    _resumed_timestep = None
    return False


def init(py_exec_path, project, group, name, id=None, max_repeated_timesteps=0):
    global wandb_run, stop_requested, _resumed_timestep, _max_repeated_timesteps
    stop_requested = False
    _resumed_timestep = None
    _max_repeated_timesteps = max_repeated_timesteps

    # The SDK spawns a Python service. In an embedded interpreter sys.executable can name the trainer.
    sys.executable = py_exec_path
    if os.name == "nt":
        site_packages = os.path.join(os.path.dirname(py_exec_path), "Lib", "site-packages")
        if site_packages not in sys.path and os.path.isdir(site_packages):
            site.addsitedir(site_packages)

    # An SDK that doesn't know this setting ignores the variable.
    os.environ.setdefault("WANDB_FINISH_TIMEOUT", str(FINISH_TIMEOUT_SECONDS))

    try:
        import wandb
    except ImportError as error:
        raise RuntimeError(f"Cannot import wandb from {site.getsitepackages()}: {error}") from error

    try:
        _intercept_stop_signal()
        resume = {"id": id, "resume": "allow"} if id else {}
        wandb_run = wandb.init(project=project, group=group, name=name, **resume)

        # Plotting against timesteps keeps runs comparable across batch sizes and restarts.
        wandb_run.define_metric(TIMESTEP_METRIC)
        wandb_run.define_metric("*", step_metric=TIMESTEP_METRIC)

        if id:
            _resumed_timestep = _last_logged_timestep()
        return wandb_run.id
    except BaseException:
        try:
            finish()
        except BaseException as error:
            # The caller reports why the run didn't start, which is the more useful of the two errors.
            print(f"wandb: closing after the failed start also failed: {error!r}")
        raise


def add_metrics(metrics):
    try:
        if not _already_logged(metrics):
            wandb_run.log(metrics)
    except KeyboardInterrupt:
        # Some SDKs deliver KeyboardInterrupt directly instead of calling the intercepted handler.
        _record_stop_request()
    return stop_requested


def finish():
    global wandb_run
    try:
        if wandb_run is not None:
            wandb_run.finish()
    finally:
        wandb_run = None
        try:
            # Finishing a run leaves the SDK's helper process, wandb-core, running until an atexit hook closes it.
            # The embedded interpreter is never shut down, so that hook doesn't run here.
            import wandb
            wandb.teardown()
        finally:
            _restore_stop_signal()
