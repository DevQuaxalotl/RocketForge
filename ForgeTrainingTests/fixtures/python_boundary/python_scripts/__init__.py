# Import the deployed receivers and replace only the viewer's external I/O in this process.
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

from . import render_receiver
from viewer_transport import install

install(render_receiver)

# Output the run log's tee must pick up; the tee test in PythonBoundary_tests.cpp is the first to import this package.
import sys

print("fixture stdout line")
sys.stderr.write("fixture stderr line\n")


class _ClosedTerminal:
    def write(self, text):
        raise OSError("closed")

    def flush(self):
        raise OSError("closed")


# A tee whose terminal went away, as when a run outlives the shell it was started from.
print("fixture line without a terminal", file=type(sys.stdout)(_ClosedTerminal()), flush=True)
