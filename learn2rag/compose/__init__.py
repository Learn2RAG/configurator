from pathlib import Path
import contextlib
import json
import logging
import os
import signal
import sqlite3
import ssl
import subprocess
import threading
import urllib.request
from typing import Any, Iterator, Optional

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
ALTER TABLE services ADD identity TEXT;
''']

# How long services get to exit after being asked to terminate before they are
# killed.
TERMINATE_TIMEOUT = 5.0


def terminate_processes(pids: list[int]) -> None:
    """Terminate the services `pids` together with their child processes and
    wait until they have exited, so that their ports and files are free again.
    Whatever still runs after TERMINATE_TIMEOUT seconds is killed.

    The services are terminated together and waited for together, so stopping
    a project takes at most about TERMINATE_TIMEOUT seconds, not that much per
    service.
    """
    processes: list[psutil.Process] = []
    for pid in pids:
        try:
            parent = psutil.Process(pid)
            tree = [parent, *parent.children(recursive=True)]
        except psutil.Error:
            tree = []
        processes += tree
        if hasattr(os, 'killpg'):
            # Each service is started in a new session, so its pid is also its
            # process group id. The group also holds descendants whose parent
            # already exited, which children() does not find.
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError as e:
                logger.debug('Could not terminate process group %s: %s', pid, e)
        else:
            for process in tree:
                with contextlib.suppress(psutil.Error):
                    process.terminate()

    _, alive = psutil.wait_procs(processes, timeout=TERMINATE_TIMEOUT)
    if alive:
        logger.warning('Killing %d processes which did not terminate within %s seconds: %s',
                       len(alive), TERMINATE_TIMEOUT, [process.pid for process in alive])
        for process in alive:
            with contextlib.suppress(psutil.Error):
                process.kill()
        psutil.wait_procs(alive, timeout=TERMINATE_TIMEOUT)


def forget_processes(pids: list[int]) -> None:
    """Drop what is kept in memory about the processes `pids`, once their
    project is stopped."""
    for pid in pids:
        active_popens.pop(pid, None)
        exit_statuses.pop(pid, None)


def init_db(con: sqlite3.Connection) -> None:
    cur = con.cursor()
    for sql in init_sql:
        try:
            cur.execute(sql)
        except sqlite3.OperationalError as e:
            logger.debug('Database initialization: %s', e)


def process_identity(pid: int) -> str | None:
    """A key that identifies the process `pid` among all processes that ever
    had this pid, or None if there is no such process.

    It is the start time from psutil's Process._get_ident(), which psutil
    itself uses against pid reuse: since boot on Linux, NetBSD and macOS, so
    it does not shift when the system clock is set, and create_time()
    elsewhere.
    """
    try:
        _, start = psutil.Process(pid)._get_ident()  # type: ignore[attr-defined]
    except psutil.Error:
        return None
    return repr(start)


def process_running(pid: int, identity: str | None = None) -> bool:
    """Whether the process recorded as `pid` is still running.

    The operating system reuses pids, e.g. after a reboot or when the
    configurator was not shut down cleanly. When the identity of the process
    (see process_identity) was recorded with the pid, a process with that pid
    but another identity is a different process and the recorded one is gone.
    Without a recorded identity, a pid owned by another user counts as reused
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
        if identity is not None:
            if process_identity(pid) != identity:
                logger.debug('Pid %s was reused by another process, treating the recorded process as stopped', pid)
                return False
        elif hasattr(os, 'getuid') and process.uids().real != os.getuid():
            # No identity was recorded (rows from older versions). Our services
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


# How long a connection waits for another thread/process holding a write lock.
DB_TIMEOUT = 30.0

_local = threading.local()
_db_path: Path


def _connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=DB_TIMEOUT)
    con.row_factory = sqlite3.Row
    return con


def use_database(path: str | Path) -> None:
    """Point all threads at the compose database in `path`, creating it if needed.

    The path is made absolute here, so every thread opens the same file even if
    the CWD changes later. Threads reconnect on their next database access.
    """
    global _db_path
    path = Path(path).absolute()
    with contextlib.closing(_connect(path)) as con:
        # WAL lets readers proceed while another connection is writing.
        con.execute('PRAGMA journal_mode=WAL')
        init_db(con)
        con.commit()
    _db_path = path


def get_connection() -> sqlite3.Connection:
    """Return this thread's own connection to the compose database.

    sqlite3 connections must not be used by several threads at once, and the UI
    serves requests from a thread pool, so each thread gets its own connection.
    SQLite's file locking (plus the busy timeout) coordinates between them, and
    between separate processes using the same database.
    """
    con: sqlite3.Connection | None = getattr(_local, 'con', None)
    if con is None or getattr(_local, 'path', None) != _db_path:
        if con is not None:
            con.close()
        con = _local.con = _connect(_db_path)
        _local.path = _db_path
    return con


@contextlib.contextmanager
def transaction() -> Iterator[sqlite3.Cursor]:
    """Run a write transaction on this thread's connection; commit, or roll back on error.

    BEGIN IMMEDIATE takes the write lock up front, so concurrent writers wait
    (up to DB_TIMEOUT) instead of failing halfway through.
    """
    con = get_connection()
    cur = con.cursor()
    cur.execute('BEGIN IMMEDIATE')
    try:
        yield cur
    except BaseException:
        con.rollback()
        raise
    else:
        con.commit()
    finally:
        cur.close()


class ProjectNotRunning(AssertionError):
    """The project was already stopped, e.g. by another thread."""


use_database(os.environ.get('COMPOSE_DB', 'compose.db'))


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
        with transaction() as cur:
            cur.execute('INSERT INTO projects (name, content) VALUES (:name, :content)', {'name': name, 'content': json.dumps(content)})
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

    def check(self) -> None:
        con = get_connection()
        cur = con.cursor()
        cur.execute('SELECT * FROM services WHERE project = :project', {'project': self.name})
        rows = cur.fetchall()
        cur.close()

        if not rows:
            # Another thread may have stopped the project (and deleted its services)
            # after this object was loaded, so re-read its state.
            self._refresh()
            return

        if not hasattr(signal, "SIGCHLD"):
            for row in rows:
                pid = row['pid']
                # another thread may forget the process at any time
                if (proc := active_popens.get(pid)) is not None:
                    ret = proc.poll()
                    if ret is not None:
                        exit_statuses[pid] = ret

        if stopped := list(filter(lambda row: not process_running(row['pid'], row['identity']), rows)):
            logger.info('Stopping project %s due to stopped services: %s', self.name, [row['name'] for row in stopped])
            try:
                self.stop(stopped=stopped)
            except ProjectNotRunning:
                # Another thread noticed the same stopped services and stopped it first.
                # It also forgot their exit statuses, so take the outcome it stored.
                logger.debug('Project %s was already stopped', self.name)
                self._refresh()

    def _refresh(self) -> None:
        cur = get_connection().cursor()
        cur.execute('SELECT running, succeeded, failed FROM projects WHERE name = :name', {'name': self.name})
        row = cur.fetchone()
        cur.close()
        if row is None:
            self.running = False
            return
        self.running = row['running']
        self.succeeded = bool(row['succeeded'])
        self.failed = bool(row['failed'])

    def healthcheck(self) -> None:
        # what it should be when there are no healthchecks defined?
        self.health = all(map(healthy, filter(None, (service.get('healthcheck', {}).get('test') for service in self.content['services'].values()))))

    @staticmethod
    def get(name: str, *, check: bool=True) -> 'Project | None':
        con = get_connection()
        cur = con.cursor()
        cur.execute('SELECT * FROM projects WHERE name = ?', (name,))
        row = cur.fetchone()
        cur.close()
        return Project._from_row(row, check=check) if row else None

    @staticmethod
    def get_all(*, check: bool=True) -> dict[str, 'Project']:
        con = get_connection()
        cur = con.cursor()
        cur.execute('SELECT * FROM projects')
        rows = cur.fetchall()
        cur.close()
        return {project.name: project for project in map(lambda row: Project._from_row(row, check=check), rows)}

    def remove(self) -> None:
        with transaction() as cur:
            cur.execute('DELETE FROM projects WHERE name = :name AND running = FALSE', {'name': self.name})
            if cur.rowcount != 1:
                raise AssertionError('Could not delete the project')

    def start(self) -> None:
        # Claim the project first, so two threads cannot start it at the same time.
        with transaction() as cur:
            cur.execute('UPDATE projects SET running = TRUE WHERE name = :name AND running = FALSE', {'name': self.name})
            if cur.rowcount != 1:
                raise AssertionError('Could not mark the project as running')

        # Writing files and launching processes can be slow, so it happens outside any transaction.
        self.services = []
        launched: list[dict[str, Any]] = []
        try:
            # files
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

            # services
            for name, service in self.content['services'].items():
                # working_dir
                if working_dir := service.get('working_dir'):
                    Path(working_dir).mkdir(parents=True, exist_ok=True)

                # command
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
                # we dont delete because for windows we need to retrive the exit code
                active_popens[proc.pid] = proc
                self.services.append(proc)
                launched.append({
                    'project': self.name,
                    'name': name,
                    'pid': proc.pid,
                    # None if the process already exited; it is then checked by pid only
                    'identity': process_identity(proc.pid),
                })

            with transaction() as cur:
                cur.executemany('INSERT INTO services (project, name, pid, identity) VALUES (:project, :name, :pid, :identity)', launched)
        except BaseException:
            # Undo: stop whatever was launched, as nothing could stop it later and
            # it would hold its ports, then release the claim on the project.
            pids = [proc.pid for proc in self.services]
            try:
                if pids:
                    logger.warning('Could not start project %s, stopping its started services: %s', self.name, pids)
                    terminate_processes(pids)
                    forget_processes(pids)
            finally:
                with transaction() as cur:
                    cur.execute('DELETE FROM services WHERE project = :project', {'project': self.name})
                    cur.execute('UPDATE projects SET running = FALSE WHERE name = :name', {'name': self.name})
            raise
        self.running = True

    def stop(self, stopped: list[dict[str, Any]]=[]) -> None:
        # FIXME: consider only main process exiting with exit code 0 as success
        # Look each status up once: another thread may forget it at any time.
        statuses = [exit_statuses.get(process['pid']) for process in stopped]
        self.succeeded = len(statuses) != 0 and all(status == 0 for status in statuses)
        self.failed = any(status is not None and status != 0 for status in statuses)
        with transaction() as cur:
            cur.execute('UPDATE projects SET running = FALSE, succeeded = :succeeded, failed = :failed WHERE name = :name AND running = TRUE', {
                'name': self.name,
                'succeeded': self.succeeded,
                'failed': self.failed,
            })
            if cur.rowcount != 1:
                raise ProjectNotRunning(f'Could not mark the project {self.name} as stopped ({cur.rowcount} != 1)')
            cur.execute('SELECT * FROM services WHERE project = :project', {'project': self.name})
            rows = cur.fetchall()
            cur.execute('DELETE FROM services WHERE project = :project', {'project': self.name})

        # Stopping can take a while (see TERMINATE_TIMEOUT), so it happens after the
        # commit, when the database is no longer locked.
        stopped_names = {process['name'] for process in stopped}
        running_pids = []
        for row in rows:
            if row['name'] in stopped_names:
                continue
            if not process_running(row['pid'], row['identity']):
                # never kill whatever process reuses the pid now
                logger.debug('Not killing process which is no longer running: %s', dict(row))
                continue
            running_pids.append(row['pid'])
        terminate_processes(running_pids)
        forget_processes([row['pid'] for row in rows])
        self.running = False
        logger.debug('Stopped project: %s', self.name)
