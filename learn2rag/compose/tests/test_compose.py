import contextlib
import os
import pathlib
import time
import unittest
import unittest.mock
import sys

import psutil

from .. import CREATE_TIME_TOLERANCE, Project, active_popens, con, exit_statuses, process_running, process_identity, same_process_identity


data_dir = pathlib.Path(__file__).parent.resolve() / 'data'
is_windows = sys.platform == 'win32'

def get_yaml_path(base_name: str) -> pathlib.Path:
    filename = f"{base_name}_win.yml" if is_windows else f"{base_name}.yml"
    return data_dir / filename

def processes_gone(pid: int) -> bool:
    """Whether the service `pid` and, on POSIX, every process of its group
    have exited."""
    if is_windows:
        return not psutil.pid_exists(pid)
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    return False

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
        pid, = (proc.pid for proc in self.project.services)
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
        assert pid not in active_popens
        assert pid not in exit_statuses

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
        pid, = (proc.pid for proc in self.project.services)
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
        # stop() returns only once the services have exited
        assert processes_gone(pid)
        assert pid not in active_popens
        assert pid not in exit_statuses

    @unittest.skipIf(is_windows, 'Windows has no SIGTERM to ignore')
    def test_stop_kills_service_ignoring_sigterm(self) -> None:
        name = 'test_stop_kills_service_ignoring_sigterm'
        with unittest.mock.patch('learn2rag.compose.TERMINATE_TIMEOUT', 0.5):
            self.project = Project.create(get_yaml_path('ignore_sigterm'), name)
            assert self.project is not None
            self.project.start()
            pid, = (proc.pid for proc in self.project.services)
            # give the shell time to set its trap
            time.sleep(0.5)
            self.project.stop()
            assert processes_gone(pid)

    def test_failed_start_stops_started_services(self) -> None:
        name = 'test_failed_start_stops_started_services'
        self.project = Project.create(get_yaml_path('start_fails'), name)
        assert self.project is not None
        with self.assertRaises(FileNotFoundError):
            self.project.start()
        # the first service was started before the second one failed
        started, = self.project.services
        assert processes_gone(started.pid)
        assert started.pid not in active_popens
        self.project = Project.get(name, check=False)
        assert self.project is not None
        assert not self.project.running
        assert con.execute('SELECT COUNT(*) FROM services WHERE project = ?', (name,)).fetchone() == (0,)

    def test_process_running_process_identity(self) -> None:
        pid = os.getpid()
        identity = process_identity(pid)
        assert identity is not None
        assert process_running(pid)
        assert process_running(pid, identity)
        # same pid, but another process
        assert not process_running(pid, 'time:0.0')

    def test_same_process_identity(self) -> None:
        assert same_process_identity('time:1000.0', 'time:1000.5')
        assert not same_process_identity('time:1000.0', 'time:1002.0')
        assert same_process_identity('time:1000.0', 'time:999.5')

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
        pid, identity = con.execute(
            'SELECT pid, identity FROM services WHERE project = ?', (name,)).fetchone()
        assert identity == process_identity(pid)
        con.execute("UPDATE services SET identity = 'time:0.0' WHERE project = ?", (name,))
        con.commit()
        return psutil.Process(pid)

    def _kill(self, process: psutil.Process) -> None:
        """Kill the process and its children (the shell's sleep), which
        would otherwise keep running and hold pytest's output open."""
        processes = [*process.children(recursive=True), process]
        for p in processes:
            with contextlib.suppress(psutil.NoSuchProcess):
                p.kill()
        psutil.wait_procs(processes, timeout=5)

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

    def _simulate_pid_taken_by_unrelated_process(self, name: str) -> psutil.Popen:
        """Start a project, end its service and give the recorded pid to an
        unrelated process, as after a reboot or an unclean shutdown."""
        self.project = Project.create(get_yaml_path('sleep'), name)
        assert self.project is not None
        self.project.start()
        service_pid, = con.execute('SELECT pid FROM services WHERE project = ?', (name,)).fetchone()
        self._kill(psutil.Process(service_pid))
        # a reused pid belongs to a process started later than the recorded
        # one; within the tolerance it would count as the same process
        time.sleep(CREATE_TIME_TOLERANCE + 0.5)
        # its own session, so that killing its process group cannot hit pytest
        unrelated = psutil.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        con.execute('UPDATE services SET pid = ? WHERE project = ?', (unrelated.pid, name))
        con.commit()
        return unrelated

    def test_pid_taken_by_unrelated_process_is_not_running(self) -> None:
        name = 'test_pid_taken_by_unrelated_process_is_not_running'
        unrelated = self._simulate_pid_taken_by_unrelated_process(name)
        try:
            # what the pipelines page does
            self.project = Project.get(name)
            assert self.project is not None
            assert not self.project.running
            assert unrelated.is_running()
        finally:
            self._kill(unrelated)

    def test_stop_does_not_kill_unrelated_process(self) -> None:
        name = 'test_stop_does_not_kill_unrelated_process'
        unrelated = self._simulate_pid_taken_by_unrelated_process(name)
        try:
            # what the stop button does
            self.project = Project.get(name, check=False)
            assert self.project is not None
            self.project.stop()
            assert not self.project.running
            assert unrelated.is_running()
        finally:
            self._kill(unrelated)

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
