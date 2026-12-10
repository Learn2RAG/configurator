from pathlib import Path
import contextlib
import json
import logging
import os
import signal
import sqlite3
import ssl
import subprocess
import sys
import urllib.request
from typing import Any, Optional

import jinja2
import psutil
import yaml

logger = logging.getLogger(__name__)
active_popens: dict[int, subprocess.Popen[Any]] = {}
# FIXME
# remove child processes immediately when they exit
import platform
import signal


exit_statuses = {}
# Windows does not support SIGCHLD
if hasattr(signal, "SIGCHLD"):
    def handle_SIGCHLD(signum: int, frame: Optional[Any]) -> None:
        with contextlib.suppress(ChildProcessError):
            while True:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if pid == 0: break
                exit_statuses[pid] = status
    signal.signal(signal.SIGCHLD, handle_SIGCHLD)


init_sql = ['''
CREATE TABLE IF NOT EXISTS projects (
  name TEXT UNIQUE NOT NULL,
  content TEXT NOT NULL,
  running BOOLEAN NOT NULL DEFAULT FALSE
);
''', '''
ALTER TABLE projects ADD succeeded BOOLEAN NOT NULL DEFAULT FALSE;
''', '''
ALTER TABLE projects ADD failed BOOLEAN NOT NULL DEFAULT FALSE;
''', '''
CREATE TABLE IF NOT EXISTS services (
  project TEXT NOT NULL,
  name TEXT NOT NULL,
  pid INTEGER NOT NULL
);
''', '''
ALTER TABLE services ADD process_start TEXT;
''']

# How far a process's start time may differ from the recorded one before the
# pid counts as reused, where it is a wall-clock time (not on Linux).
CREATE_TIME_TOLERANCE = 1.0


def kill_process(pid: int) -> None:
    if hasattr(os, 'killpg'):
        logger.debug('Using os.killpg for process group %s', pid)
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    else:
        try:
            parent = psutil.Process(pid)
            procs = parent.children(recursive=True)
            procs.append(parent)

            logger.debug('Found process tree for %s with %d processes', pid, len(procs))

            for p in procs:
                try:
                    logger.debug('Terminating process %s', p.pid)
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass

            logger.debug('Waiting up to 5 seconds for processes to terminate and release ports...')
            gone, alive = psutil.wait_procs(procs, timeout=5)

            if alive:
                logger.warning('%d processes refused to terminate gracefully. Forcing kill.', len(alive))
                for p in alive:
                    try:
                        logger.debug('Force killing process %s', p.pid)
                        p.kill()
                    except psutil.NoSuchProcess:
                        pass
            else:
                logger.debug('All processes in tree %s terminated gracefully.', pid)

        except psutil.NoSuchProcess:
            logger.debug('Process %s already stopped, nothing to kill.', pid)


def init_db(con: sqlite3.Connection) -> None:
    cur = con.cursor()
    for sql in init_sql:
        try:
            cur.execute(sql)
        except sqlite3.OperationalError as e:
            logger.debug('Database initialization: %s', e)


def _linux_boot_id() -> str | None:
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        return None


def process_start(pid: int) -> str | None:
    """A key that identifies the process `pid` among all processes that ever
    had this pid, or None if there is no such process.

    On Linux it is the boot id and the start time in clock ticks since boot,
    read from /proc. psutil's create_time() is derived from the wall clock
    there and shifts when the system clock is set (NTP, manually), which
    would make a running process look like another one. Elsewhere the start
    time is stored by the operating system and create_time() is stable.
    """
    if sys.platform.startswith('linux') and (boot_id := _linux_boot_id()):
        try:
            stat = Path(f'/proc/{pid}/stat').read_text()
        except OSError:
            return None
        # the command name in parentheses may contain spaces; field 22
        # (starttime) is the 20th after the closing parenthesis
        start_ticks = stat[stat.rindex(')') + 2:].split()[19]
        return f'linux:{boot_id}:{start_ticks}'
    try:
        return f'time:{psutil.Process(pid).create_time()!r}'
    except psutil.Error:
        return None


def same_process_start(recorded: str, current: str) -> bool:
    if recorded.startswith('time:') and current.startswith('time:'):
        return abs(float(recorded[5:]) - float(current[5:])) <= CREATE_TIME_TOLERANCE
    return recorded == current


def process_running(pid: int, start: str | None = None) -> bool:
    """Whether the process recorded as `pid` is still running.

    The operating system reuses pids, e.g. after a reboot or when the
    configurator was not shut down cleanly. When the start of the process
    (see process_start) was recorded with the pid, a process with that pid
    but another start is a different process and the recorded one is gone.
    Without a recorded start, a pid owned by another user counts as reused
    (POSIX only).
    """
    # I comment it because it seems for windows kill(pid,0) does not work
    # try:
    #     process = psutil.Process(pid)
    #     os.kill(pid, 0)
    # except psutil.NoSuchProcess:
    #     return False
    # else:
    #     return process.is_running()
    try:
        process = psutil.Process(pid)
        if start is not None:
            current = process_start(pid)
            if current is None or not same_process_start(start, current):
                logger.debug('Pid %s was reused by another process, treating the recorded process as stopped', pid)
                return False
        elif hasattr(os, 'getuid') and process.uids().real != os.getuid():
            # No start was recorded (rows from older versions). Our services
            # run as our own user, so a pid owned by another user was reused,
            # e.g. by a system process after a reboot.
            logger.debug('Pid %s is owned by uid %s, treating the recorded process as stopped', pid, process.uids().real)
            return False
    except psutil.Error:
        return False
    else:
        return bool(process.is_running())

def healthy(value: list[str]) -> bool:
    assert len(value) == 4
    assert value[0:3] == ['CMD', 'curl' ,'-f']
    url = value[3]
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(url, timeout=1, context=ctx):
            return True
    except Exception:
        return False


con = sqlite3.connect(
    os.environ.get('COMPOSE_DB', 'compose.db'),
    # FIXME
    check_same_thread=False,
)
init_db(con)


class Project():
    name: str
    content: dict[str, Any]

    @staticmethod
    def create(
            compose_file: str | Path,
            name: str,
            *,
            template: bool = False,
            template_context: dict[str, Any] = {},
    ) -> 'Project | None':
        if template:
            content = yaml.safe_load(jinja2.Template(Path(compose_file).read_text()).render(template_context))
        else:
            with open(compose_file) as f:
                content = yaml.safe_load(f)
        assert len(content['services']) > 0
        cur = con.cursor()
        cur.execute('BEGIN EXCLUSIVE')
        try:
            cur.execute('INSERT INTO projects (name, content) VALUES (:name, :content)', {'name': name, 'content': json.dumps(content)})
        except sqlite3.IntegrityError as e:
            con.rollback()
            raise e
        con.commit()
        cur.close()
        return Project.get(name, check=False)

    @staticmethod
    def _from_row(row: sqlite3.Row, *, check: bool) -> 'Project':
        project = Project()
        project.name = row['name']
        project.content = json.loads(row['content'])
        project.running = row['running']
        project.health = False
        project.succeeded = bool(row['succeeded'])
        project.failed = bool(row['failed'])

        if check and project.running:
            project.check()

        if project.running:
            project.healthcheck()

        return project
    # TODO : check for memory leak
    # If a process stops on its own, check() runs and cleans up the dictionary. But if a user manually stops a project (triggering Project.stop() directly), check() never runs. The processes are killed, but their handles stay in active_popens forever, causing a memory leak
    def check(self) -> None:
        cur = con.cursor()
        cur.row_factory = sqlite3.Row  # type: ignore[assignment]
        cur.execute('SELECT * FROM services WHERE project = :project', {'project': self.name})
        rows = cur.fetchall()
        cur.close()

        if not hasattr(signal, "SIGCHLD"):
            for row in rows:
                pid = row['pid']
                if pid in active_popens:
                    ret = active_popens[pid].poll()
                    if ret is not None:
                        exit_statuses[pid] = ret

        if stopped := list(filter(lambda row: not process_running(row['pid'], row['process_start']), rows)):
            logger.info('Stopping project %s due to stopped services: %s', self.name, [row['name'] for row in stopped])
            self.stop(stopped=stopped)

            for process in stopped:
                pid = process['pid']
                if pid in active_popens:
                    del active_popens[pid]

    def healthcheck(self) -> None:
        # what it should be when there are no healthchecks defined?
        self.health = all(map(healthy, filter(None, (service.get('healthcheck', {}).get('test') for service in self.content['services'].values()))))

    @staticmethod
    def get(name: str, *, check: bool=True) -> 'Project | None':
        cur = con.cursor()
        cur.row_factory = sqlite3.Row  # type: ignore[assignment]
        cur.execute('SELECT * FROM projects WHERE name = ?', (name,))
        row = cur.fetchone()
        cur.close()
        return Project._from_row(row, check=check) if row else None

    @staticmethod
    def get_all(*, check: bool=True) -> dict[str, 'Project']:
        cur = con.cursor()
        cur.row_factory = sqlite3.Row  # type: ignore[assignment]
        cur.execute('SELECT * FROM projects')
        rows = cur.fetchall()
        cur.close()
        return {project.name: project for project in map(lambda row: Project._from_row(row, check=check), rows)}

    def remove(self) -> None:
        cur = con.cursor()
        cur.execute('BEGIN EXCLUSIVE')
        cur.execute('DELETE FROM projects WHERE name = :name AND running = FALSE', {'name': self.name})
        if cur.rowcount != 1:
            con.rollback()
            raise AssertionError('Could not delete the project')
        con.commit()
        cur.close()

    def start(self) -> None:
        cur = con.cursor()
        cur.execute('BEGIN EXCLUSIVE')
        cur.execute('UPDATE projects SET running = TRUE WHERE name = :name AND running = FALSE', {'name': self.name})
        if cur.rowcount != 1:
            con.rollback()
            raise AssertionError('Could not mark the project as running')

        # files
        try:
            for file in self.content.get('files', []):
                file_path = Path(file['path']).expanduser().absolute()
                if not file_path.exists() or file.get('force', True):
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    if 'content' in file:
                        content = file['content']
                    elif 'src' in file:
                        content = Path(file['src']).read_text()
                    else:
                        raise NotImplementedError(file)
                    file_path.write_text(content)
        except Exception as e:
            con.rollback()
            raise e

        # services
        self.services = []
        for name, service in self.content['services'].items():
            # working_dir
            if working_dir := service.get('working_dir'):
                Path(working_dir).mkdir(parents=True, exist_ok=True)

            # command
            try:
                popen_args = dict(
                    cwd=working_dir,
                    env=os.environ | service.get('environment', {}),
                )
                if hasattr(subprocess, 'CREATE_NEW_PROCESS_GROUP'):
                    popen_args |= dict(
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                    )
                else:
                    popen_args |= dict(
                        start_new_session=True,
                    )
                proc = subprocess.Popen(service['command'], **popen_args)
            except Exception as e:
                # TODO stop already started processes immediately
                con.rollback()
                raise e
            self.services.append(proc)
            active_popens[proc.pid] = proc
            cur.execute('INSERT INTO services (project, name, pid, process_start) VALUES (:project, :name, :pid, :process_start)', {
                'project': self.name,
                'name': name,
                'pid': proc.pid,
                # None if the process already exited; it is then checked by pid only
                'process_start': process_start(proc.pid),
            })
            # we dont delete because for windows we need to retrive the exit code
            # del proc
            # what if insert failed?
        con.commit()
        cur.close()
        self.running = True

    def stop(self, stopped: list[dict[str, Any]]=[]) -> None:
        # FIXME: consider only main process exiting with exit code 0 as success
        self.succeeded = len(stopped) != 0 and all(process['pid'] in exit_statuses for process in stopped) and all(exit_statuses[process['pid']] == 0 for process in stopped)
        self.failed = any(process['pid'] in exit_statuses and exit_statuses[process['pid']] != 0 for process in stopped)
        cur = con.cursor()
        cur.row_factory = sqlite3.Row  # type: ignore[assignment]
        cur.execute('BEGIN EXCLUSIVE')
        cur.execute('UPDATE projects SET running = FALSE, succeeded = :succeeded, failed = :failed WHERE name = :name AND running = TRUE', {
            'name': self.name,
            'succeeded': self.succeeded,
            'failed': self.failed,
        })
        if cur.rowcount != 1:
            con.rollback()
            raise AssertionError(f'Could not mark the project {self.name} as stopped ({cur.rowcount} != 1)')
        cur.execute('SELECT * FROM services WHERE project = :project', {'project': self.name})
        for row in cur.fetchall():
            if row['name'] not in {process['name'] for process in stopped}:
                if not process_running(row['pid'], row['process_start']):
                    # never kill whatever process reuses the pid now
                    logger.debug('Not killing process which is no longer running: %s', dict(row))
                    continue
                try:
                    kill_process(row['pid'])
                    # TODO wait for services to actually terminate
                except (ProcessLookupError, OSError):
                    logger.debug('Attempted to stop a process which does not exist: %s', dict(row))
                except Exception as e:
                    logger.debug('Attempted to stop a process but got exception: %s, %s', dict(row), e)
        cur.execute('DELETE FROM services WHERE project = :project', {'project': self.name})
        con.commit()
        cur.close()
        self.running = False
        logger.debug('Stopped project: %s', self.name)
