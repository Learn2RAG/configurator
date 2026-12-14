import pathlib
import tempfile
import time
import unittest
import sys

import yaml

from .. import Project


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


class StderrFileTestCase(unittest.TestCase):
    def run_project(self, name: str, script: str) -> tuple[Project, str]:
        with tempfile.TemporaryDirectory() as tmp:
            log = pathlib.Path(tmp) / 'logs' / 'error.log'
            command = ['cmd.exe', '/c', script] if is_windows else ['/bin/sh', '-c', script]
            project_file = pathlib.Path(tmp) / 'project.yml'
            project_file.write_text(yaml.safe_dump({'services': {'qdrant': {'command': command, 'stderr_file': str(log)}}}))
            project = Project.create(project_file, name)
            assert project is not None
            self.addCleanup(project.remove)
            project.start()
            current: Project | None = None
            for _ in range(50):
                current = Project.get(name)
                assert current is not None
                if not current.running:
                    break
                time.sleep(0.1)
            assert current is not None
            return current, log.read_text(encoding='utf-8') if log.exists() else ''

    def test_failure_is_written(self) -> None:
        project, log = self.run_project('stderr_failure', 'echo Address in use 1>&2 && exit 3')
        self.assertTrue(project.failed)
        self.assertIn('Address in use', log)
        self.assertRegex(log, r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} ERROR    qdrant exited with status 3')

    def test_success_is_not_written(self) -> None:
        project, log = self.run_project('stderr_success', 'echo started && exit 0')
        self.assertTrue(project.succeeded)
        self.assertEqual(log, '')
