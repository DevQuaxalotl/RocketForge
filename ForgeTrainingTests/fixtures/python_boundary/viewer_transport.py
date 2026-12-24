"""Local subprocess and UDP transports for the real viewer receiver."""

import _thread
import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock


def install(receiver):
    process = Mock()
    process.poll.return_value = None
    frame_socket = Mock()
    command_socket = Mock()
    sockets = iter((frame_socket, command_socket))

    def launch(command, *, cwd, creationflags):
        import wandb
        assert (_thread.interrupt_main is wandb.original_interrupt) == (wandb._active is None)
        assert wandb._helper_running == (wandb._active is not None)
        assert all(os.path.isfile(path) for path in command) and os.path.isdir(cwd)
        assert creationflags == getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if process.terminate.called:
            process.wait.assert_called()
            if frame_socket.sendto.called:
                frame_socket.close.assert_called_once()
                command_socket.close.assert_called_once()
        return process

    def receive(_size):
        payload, address = frame_socket.sendto.call_args.args
        frame = json.loads(payload)
        assert address == ("127.0.0.1", 9273)
        assert frame["game_speed"] == 2 and frame["paused"]
        assert frame["context_label"] == "fixture" and frame["spectate_car_id"] == 0
        assert frame["cars"][0]["car_id"] == 11 and frame["gamemode"] == "soccar"
        if command_socket.recvfrom.call_count > 1:
            raise BlockingIOError
        return b"pause", address

    command_socket.recvfrom.side_effect = receive
    receiver.socket = SimpleNamespace(socket=lambda *args: next(sockets), AF_INET=2, SOCK_DGRAM=2)
    receiver.subprocess = SimpleNamespace(
        Popen=launch, CREATE_NEW_PROCESS_GROUP=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        TimeoutExpired=subprocess.TimeoutExpired,
    )
    receiver._ensure_rsvis_deps = Mock()
    receiver._make_kill_on_close_job = Mock(return_value=None)
    receiver.time = SimpleNamespace(sleep=Mock())
