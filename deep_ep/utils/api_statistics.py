"""Compatibility interfaces for legacy Buffer Python API statistics."""

from atexit import register
from collections import deque
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from json import dumps
from multiprocessing import get_context
from os import environ, name as os_name, replace, write
from pathlib import Path
from re import compile
from threading import Event, Lock, Thread
from time import monotonic, perf_counter_ns
from warnings import warn

_DEFAULT_LOG_ENABLE = True
_DEFAULT_LOG_PATH = Path("/dockerdata/.trmt/log")
_DEFAULT_LOG_CONSOLE_OUTPUT = False
_DEFAULT_LOG_INTERVAL = 60
_MAX_LOG_BYTES = 100 * 1024 * 1024
_MAX_LOG_BACKUPS = 5
_MAX_PENDING_RECORDS = 100_000
_CONFIG_WRITE_TIMEOUT_SECONDS = 5.0
_STATISTICS_WRITE_TIMEOUT_SECONDS = 5.0
_PROCESS_STOP_TIMEOUT_SECONDS = 0.5
_THREAD_JOIN_TIMEOUT_SECONDS = (
    max(_CONFIG_WRITE_TIMEOUT_SECONDS, _STATISTICS_WRITE_TIMEOUT_SECONDS)
    + 2 * _PROCESS_STOP_TIMEOUT_SECONDS
    + 0.1
)
_LOG_BACKUP_PATTERN = compile(r"^buffer_(\d+)\.log$")


def _close_write_process(process, name: str) -> None:
    if process.is_alive():
        warn(
            f"Python API statistics {name} process is still alive after kill",
            RuntimeWarning,
        )
        return
    try:
        process.close()
    except Exception as error:
        warn(
            f"Python API statistics {name} process close failed: {error}",
            RuntimeWarning,
        )


def _bool_env(name: str, default: bool) -> bool:
    value = environ.get(name)
    if value is None:
        return default
    return value == "true" if value in ("true", "false") else default


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(environ.get(name, str(default))))
    except ValueError:
        return default


def _path_env(name: str, default: Path) -> Path:
    return Path(environ.get(name, str(default)))


def _write_log(path: Path, text: str) -> None:
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            encoded = text.encode("utf-8")
            if path.name == "buffer.log" and path.exists():
                if path.stat().st_size + len(encoded) > _MAX_LOG_BYTES:
                    backups = []
                    for candidate in path.parent.iterdir():
                        match = _LOG_BACKUP_PATTERN.fullmatch(candidate.name)
                        if match:
                            backups.append((int(match.group(1)), candidate))
                    backups.sort()
                    if len(backups) >= _MAX_LOG_BACKUPS:
                        backups.pop(0)[1].unlink()
                    next_index = backups[-1][0] + 1 if backups else 0
                    replace(path, path.with_name(f"buffer_{next_index}.log"))
            with path.open("a", encoding="utf-8") as stream:
                stream.write(text)
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _write_config(log_path: Path) -> None:
    import fcntl

    try:
        package_version = version("ascend-deepep")
    except PackageNotFoundError:
        package_version = "source"
    entry = {
        "deepep_version": package_version,
        "timestamp": datetime.now().isoformat(timespec="microseconds"),
    }
    config = log_path.parent / "deepep.config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    lock_path = config.with_suffix(config.suffix + ".lock")
    with lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            with config.open("a", encoding="utf-8") as stream:
                stream.write(dumps(entry, sort_keys=True) + "\n")
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _write_log_process(path: Path, text: str) -> bool:
    if os_name != "posix":
        try:
            _write_log(path, text)
            return True
        except Exception as error:
            warn(f"Python API statistics log write failed: {error}", RuntimeWarning)
            return False

    process = get_context("spawn").Process(
        target=_write_log, args=(path, text), daemon=True
    )
    try:
        process.start()
        process.join(_STATISTICS_WRITE_TIMEOUT_SECONDS)
        if process.is_alive():
            process.terminate()
            process.join(_PROCESS_STOP_TIMEOUT_SECONDS)
            if process.is_alive():
                process.kill()
                process.join(_PROCESS_STOP_TIMEOUT_SECONDS)
            warn("Python API statistics log write timed out", RuntimeWarning)
            return False
        if process.exitcode:
            warn(
                f"Python API statistics log process exited with {process.exitcode}",
                RuntimeWarning,
            )
            return False
        return True
    except Exception as error:
        warn(f"Python API statistics log process failed: {error}", RuntimeWarning)
        return False
    finally:
        _close_write_process(process, "log")


def _write_config_process(log_path: Path) -> bool:
    if os_name != "posix":
        try:
            _write_config(log_path)
            return True
        except Exception as error:
            warn(f"Python API statistics config write failed: {error}", RuntimeWarning)
            return False

    process = get_context("spawn").Process(
        target=_write_config, args=(log_path,), daemon=True
    )
    try:
        process.start()
        process.join(_CONFIG_WRITE_TIMEOUT_SECONDS)
        if process.is_alive():
            process.terminate()
            process.join(_PROCESS_STOP_TIMEOUT_SECONDS)
            if process.is_alive():
                process.kill()
                process.join(_PROCESS_STOP_TIMEOUT_SECONDS)
            warn("Python API statistics config write timed out", RuntimeWarning)
            return False
        if process.exitcode:
            warn(
                f"Python API statistics config process exited with {process.exitcode}",
                RuntimeWarning,
            )
            return False
        return True
    except Exception as error:
        warn(f"Python API statistics config process failed: {error}", RuntimeWarning)
        return False
    finally:
        _close_write_process(process, "config")


def _write_console(text: str) -> None:
    for line in text.splitlines(keepends=True):
        encoded = line.encode("utf-8")
        write(1, encoded if encoded.endswith(b"\n") else encoded + b"\n")


class ApiStatistics:
    def __init__(self) -> None:
        self.enabled = _bool_env("TRMT_LOG_ENABLE", _DEFAULT_LOG_ENABLE)
        self.log_path = _path_env("TRMT_LOG_PATH", _DEFAULT_LOG_PATH)
        self.console_output = _bool_env(
            "TRMT_LOG_CONSOLE_OUTPUT", _DEFAULT_LOG_CONSOLE_OUTPUT
        )
        self.interval = _int_env("TRMT_LOG_INTERVAL", _DEFAULT_LOG_INTERVAL)
        self._pending = deque(maxlen=_MAX_PENDING_RECORDS)
        self._cached_totals = {}
        self._stop = Event()
        self._thread = None
        self._config_thread = None
        if self.enabled:
            self._config_thread = Thread(target=self._run_config, daemon=True)
            self._config_thread.start()
            self._thread = Thread(target=self._run, daemon=True)
            self._thread.start()

    def record(self, api_name: str, duration_ns: int) -> None:
        if self.enabled:
            self._pending.append((api_name, duration_ns))

    def _run_config(self) -> None:
        _write_config_process(self.log_path)

    def _run(self) -> None:
        ticks = 0
        try:
            while not self._stop.wait(1.0):
                self._drain_pending_to_cache()
                ticks += 1
                if ticks == self.interval:
                    if not self._drain_cache_to_file():
                        return
                    ticks = 0
        except Exception as error:
            self.enabled = False
            self._stop.set()
            warn(f"Python API statistics writer stopped: {error}", RuntimeWarning)
            return
        self._drain_pending_to_cache()
        self._drain_cache_to_file()

    def _drain_pending_to_cache(self) -> None:
        while True:
            try:
                api_name, duration_ns = self._pending.popleft()
            except IndexError:
                break
            count, total_ns = self._cached_totals.get(api_name, (0, 0))
            self._cached_totals[api_name] = (count + 1, total_ns + duration_ns)

    def _drain_cache_to_file(self) -> bool:
        if not self._cached_totals:
            return True
        totals = self._cached_totals
        self._cached_totals = {}

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        text = "".join(
            f"{timestamp}, {api_name}, {count}, {total_ns // count}\n"
            for api_name, (count, total_ns) in totals.items()
        )
        if not _write_log_process(self.log_path / "buffer.log", text):
            self.enabled = False
            self._stop.set()
            return False
        if self.console_output:
            _write_console(text)
        return True

    def stop(self) -> None:
        self.enabled = False
        self._stop.set()
        deadline = monotonic() + _THREAD_JOIN_TIMEOUT_SECONDS
        for thread in (self._thread, self._config_thread):
            if thread is None:
                continue
            thread.join(max(0.0, deadline - monotonic()))
            if thread.is_alive():
                warn("Python API statistics writer did not stop before timeout", RuntimeWarning)


_STATISTICS = None
_STATISTICS_LOCK = Lock()
_INITIALIZED = False


def initialize_api_statistics() -> None:
    global _INITIALIZED, _STATISTICS
    if _INITIALIZED:
        return
    with _STATISTICS_LOCK:
        if _INITIALIZED:
            return
        try:
            _STATISTICS = ApiStatistics()
            register(_STATISTICS.stop)
        except Exception as error:
            warn(f"Python API statistics unavailable: {error}", RuntimeWarning)
        finally:
            _INITIALIZED = True


def record_native(api_name: str, function, *args, **kwargs):
    statistics = _STATISTICS
    start_ns = 0
    record_enabled = False
    if statistics is not None and statistics.enabled:
        try:
            start_ns = perf_counter_ns()
            record_enabled = True
        except Exception:
            pass
    result = function(*args, **kwargs)
    if record_enabled:
        try:
            statistics.record(api_name, perf_counter_ns() - start_ns)
        except Exception:
            pass
    return result
