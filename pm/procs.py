"""Who holds the dashboard's ports, and clearing what an earlier session left behind.

    holder = port_holder(8000)            # Process(pid, ppid, command) or None
    lineage(holder.pid)                    # the process and its parents, up to launchd
    stop([pid, ...])                       # SIGTERM, then wait for them to exit

`portfolio-manager start` runs its servers under honcho. When that session dies without
stopping them (a closed terminal, a killed parent), they keep the ports and the next
`start` fails; cmd_start uses this module to tell those leftovers from a session that is
still running or an unrelated program.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    command: str


def process(pid: int) -> Process | None:
    out = subprocess.run(["ps", "-o", "ppid=,command=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    ppid, _, command = out.partition(" ")
    return Process(pid, int(ppid), command.strip())


def port_holder(port: int) -> Process | None:
    """The process listening on a local TCP port, if any."""
    out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True).stdout
    pids = [int(p) for p in out.split()]
    return process(pids[0]) if pids else None


def lineage(pid: int) -> list[Process]:
    """The process, its parent, and so on up to (not including) launchd/init."""
    chain = []
    while pid > 1 and (p := process(pid)) is not None:
        chain.append(p)
        pid = p.ppid
    return chain


def stop(pids: list[int], timeout: float = 5.0) -> bool:
    """SIGTERM each process, then wait until all have exited; False if some outlived the timeout."""
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):  # already gone
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(process(pid) is None for pid in pids):
            return True
        time.sleep(0.1)
    return False
