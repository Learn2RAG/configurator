import os
import pathlib
import time
import unittest
import sys

from unittest import mock

import psutil

from .. import Project, con, process_running, process_start, same_process_start


data_dir = pathlib.Path(__file__).parent.resolve() / 'data'
is_windows = sys.platform == 'win32'

def get_yaml_path(base_name: str) -> pathlib.Path:
    filename = f"{base_name}_win.yml" if is_windows else f"{base_name}.yml"
    return data_dir / filename

class ComposeTestCase(unittest.TestCase):
    project: Project | None

    def setUp(self) -> None:
        self.project = None

    def tearDown(self) -> None:
        if self.project is not None:
            self.project.remove()

    def test_zero_exitcode(self) -> None:
        name = 'test_zero_exitcode'
        self.project = Project.create(get_yaml_path('zero_exitcode'), name)
        assert self.project is not None
        self.project.start()
        assert self.project.running
        for _ in range(20):
            self.project = Project.get(name)
            assert self.project is not None, "Project disappeared unexpectedly"
            if not self.project.running:
                break
            time.sleep(0.1)
        self.project = Project.get(name)
        assert self.project is not None
        assert not self.project.running
        assert self.project.succeeded
        assert not self.project.failed

    def test_nonzero_exitcode(self) -> None:
        name = 'test_nonzero_exitcode'
        self.project = Project.create(get_yaml_path('nonzero_exitcode'), name)
        assert self.project is not None
        self.project.start()
        assert self.project.running
        for _ in range(20):
            self.project = Project.get(name)
            assert self.project is not None, "Project disappeared unexpectedly"
            if not self.project.running:
                break
            time.sleep(0.1)
        self.project = Project.get(name)
        assert self.project is not None
        assert not self.project.running
        assert not self.project.succeeded
        assert self.project.failed

    def test_stop(self) -> None:
        name = 'stop'
        self.project = Project.create(get_yaml_path('sleep'), name)
        assert self.project is not None
        self.project.start()
        assert self.project.running
        for _ in range(20):
            self.project = Project.get(name)
            assert self.project is not None, "Project disappeared unexpectedly"
            if not self.project.running:
                break
            time.sleep(0.1)
        self.project = Project.get(name)
        assert self.project is not None
        assert self.project.running
        self.project.stop()
        assert not self.project.running
        assert not self.project.succeeded
        assert not self.project.failed

    def test_process_running_process_start(self) -> None:
        pid = os.getpid()
        start = process_start(pid)
        assert start is not None
        assert process_running(pid)
        assert process_running(pid, start)
        # same pid, but another process
        assert not process_running(pid, start + '0')

    def test_same_process_start(self) -> None:
        assert same_process_start('time:1000.0', 'time:1000.5')
        assert not same_process_start('time:1000.0', 'time:1002.0')
        assert same_process_start('linux:boot:123', 'linux:boot:123')
        assert not same_process_start('linux:boot:123', 'linux:boot:124')
        # same start time since boot, but after a reboot
        assert not same_process_start('linux:boot:123', 'linux:other:123')

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux only')
    def test_process_start_ignores_wall_clock_on_linux(self) -> None:
        pid = os.getpid()
        start = process_start(pid)
        assert start is not None and start.startswith('linux:')
        # psutil's create_time() shifts when the system clock is set
        with mock.patch.object(psutil.Process, 'create_time', return_value=0.0):
            assert process_start(pid) == start
            assert process_running(pid, start)

    @unittest.skipUnless(hasattr(os, 'getuid') and os.getuid() != 0, 'needs POSIX and a non-root user')
    def test_process_running_other_user_without_create_time(self) -> None:
        # pid 1 (init) is owned by root
        assert not process_running(1)
        assert process_running(os.getpid())

    def _simulate_reused_pid(self, name: str) -> psutil.Process:
        """Start a project and make its recorded service look like a process
        that is gone, while its pid now belongs to a live process."""
        self.project = Project.create(get_yaml_path('sleep'), name)
        assert self.project is not None
        self.project.start()
        pid, start = con.execute(
            'SELECT pid, process_start FROM services WHERE project = ?', (name,)).fetchone()
        assert start == process_start(pid)
        con.execute("UPDATE services SET process_start = process_start || '0' WHERE project = ?", (name,))
        con.commit()
        return psutil.Process(pid)

    def _kill(self, process: psutil.Process) -> None:
        process.kill()
        process.wait(timeout=5)

    def test_reused_pid_is_not_running(self) -> None:
        name = 'test_reused_pid_is_not_running'
        process = self._simulate_reused_pid(name)
        try:
            self.project = Project.get(name)
            assert self.project is not None
            assert not self.project.running
            assert process.is_running()
        finally:
            self._kill(process)

    def test_stop_does_not_kill_reused_pid(self) -> None:
        name = 'test_stop_does_not_kill_reused_pid'
        process = self._simulate_reused_pid(name)
        try:
            self.project = Project.get(name, check=False)
            assert self.project is not None
            assert self.project.running
            self.project.stop()
            assert not self.project.running
            assert process.is_running()
        finally:
            self._kill(process)
