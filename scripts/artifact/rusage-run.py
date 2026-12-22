#!/usr/bin/env python3
"""Run one command and report its wall time and peak resident set from getrusage.

Usage:
  rusage-run.py [--out FILE] [--timeout SEC] -- CMD [ARGS...]

The command inherits stdin, stdout and stderr. When it ends, one line is written to FILE (or to
stderr without --out):

  wall_s=<s> user_s=<s> sys_s=<s> max_rss_kib=<KiB> exit=<code> timed_out=<0|1>

Peak RSS is the child's ru_maxrss from wait4(2). macOS reports ru_maxrss in bytes and Linux in
KiB; the output is KiB on both. On Linux the value has a floor of about 10 MB, the launching
interpreter's image that the kernel charges to a spawned child. This replaces GNU
`/usr/bin/time -v`, which macOS does not ship.
The exit status is the command's own, 124 on timeout (the command's process group is killed),
and 128 + N when a signal N ended it. Python 3 standard library only (posix_spawn from 3.8).
"""

import os
import signal
import subprocess
import sys
import threading
import time


def usage(code):
    sys.stderr.write(__doc__)
    sys.exit(code)


def main(argv):
    out_path = None
    timeout = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out" and i + 1 < len(argv):
            out_path = argv[i + 1]
            i += 2
        elif a == "--timeout" and i + 1 < len(argv):
            timeout = float(argv[i + 1])
            i += 2
        elif a == "--":
            i += 1
            break
        elif a in ("-h", "--help"):
            usage(0)
        else:
            usage(2)
    cmd = argv[i:]
    if not cmd:
        usage(2)

    t0 = time.monotonic()
    proc = None
    try:
        pid = None
        if hasattr(os, "posix_spawnp"):
            # A spawned child never holds a copy of this interpreter, so its ru_maxrss is the
            # command's own peak (a fork would count the forked Python image too).
            try:
                pid = os.posix_spawnp(cmd[0], cmd, os.environ, setsid=True)
            except NotImplementedError:
                # Pythons built for an older macOS deployment target lack POSIX_SPAWN_SETSID.
                pid = None
        if pid is None:
            proc = subprocess.Popen(cmd, start_new_session=True)
            pid = proc.pid
    except OSError as e:
        sys.stderr.write("rusage-run.py: cannot run %s: %s\n" % (cmd[0], e))
        return 127
    timed_out = threading.Event()

    def kill():
        timed_out.set()
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass

    # The child runs in its own session, so a Ctrl-C or kill aimed at the caller would leave it
    # running; take it down with us.
    interrupted = []

    def forward(signum, _frame):
        interrupted.append(signum)
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, forward)

    timer = None
    if timeout is not None and timeout > 0:
        timer = threading.Timer(timeout, kill)
        timer.daemon = True
        timer.start()
    while True:
        try:
            _, status, ru = os.wait4(pid, 0)
            break
        except InterruptedError:
            continue
    wall = time.monotonic() - t0
    if timer is not None:
        timer.cancel()
    if proc is not None:
        # The child has been reaped here; keep Popen from waiting on it again.
        proc.returncode = 0

    unit = 1 if sys.platform == "darwin" else 1024
    max_rss_kib = ru.ru_maxrss * unit // 1024
    if os.WIFSIGNALED(status):
        code = 128 + os.WTERMSIG(status)
    else:
        code = os.WEXITSTATUS(status)
    if timed_out.is_set():
        code = 124
    if interrupted:
        code = 128 + interrupted[0]
    line = "wall_s=%.3f user_s=%.3f sys_s=%.3f max_rss_kib=%d exit=%d timed_out=%d\n" % (
        wall,
        ru.ru_utime,
        ru.ru_stime,
        max_rss_kib,
        code,
        1 if timed_out.is_set() else 0,
    )
    if out_path:
        with open(out_path, "w") as f:
            f.write(line)
    else:
        sys.stderr.write(line)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
