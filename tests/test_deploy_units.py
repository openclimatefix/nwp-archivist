import re
from pathlib import Path
from typing import Final

DEPLOY_DIR: Final[Path] = Path(__file__).parent.parent / "deploy"
SERVICES: Final[tuple[str, ...]] = (
    "nwp-archive.service",
    "nwp-archive-mogreps.service",
    "nwp-archive-mogreps-g.service",
)
MET_OFFICE_SERVICES: Final[tuple[str, ...]] = (
    "nwp-archive-mogreps.service",
    "nwp-archive-mogreps-g.service",
)


def _setting(unit: str, key: str) -> str:
    text = (DEPLOY_DIR / unit).read_text()
    match = re.search(rf"^{key}=(.+)$", text, flags=re.MULTILINE)
    assert match is not None, f"{unit} has no {key}="
    return match.group(1)


def _flag(unit: str, flag: str) -> str | None:
    match = re.search(rf"{flag} (\S+)", _setting(unit, "ExecStart"))
    return match.group(1) if match else None


def test_every_service_has_a_timer() -> None:
    for service in SERVICES:
        assert (DEPLOY_DIR / service.replace(".service", ".timer")).exists()


SHARED_LOCK: Final[str] = "/usr/bin/flock %t/nwp-archive-recorders.lock "


def test_working_directory_holds_the_executable() -> None:
    for service in SERVICES:
        working_directory = _setting(service, "WorkingDirectory")
        command = _setting(service, "ExecStart").removeprefix(SHARED_LOCK)
        assert command.startswith(f"{working_directory}/.venv/bin/archive-record ")


def test_the_services_take_turns_through_one_shared_lock() -> None:
    # Their memory peaks must never add up inside the 8 GB virtual machine.
    for service in SERVICES:
        assert _setting(service, "ExecStart").startswith(SHARED_LOCK)


def _gib(size: str) -> float:
    assert size.endswith("G"), size
    return float(size.removesuffix("G"))


def test_each_service_is_capped_below_the_virtual_machine_memory() -> None:
    # The virtual machine has 8 GB; one service runs at a time, beside the OS and a small logger.
    for service in SERVICES:
        high, peak = _gib(_setting(service, "MemoryHigh")), _gib(_setting(service, "MemoryMax"))
        assert high < peak <= 6.5
        assert _setting(service, "MemorySwapMax") == "2G"


def test_no_service_can_hold_the_shared_lock_for_ever() -> None:
    for service in SERVICES:
        assert _setting(service, "TimeoutStartSec") == "3h"


def test_cache_paths_default_to_mnt_data_and_follow_the_settings_file() -> None:
    for service in SERVICES:
        text = (DEPLOY_DIR / service).read_text()
        # systemd lets EnvironmentFile= override Environment=, so the settings file can move it.
        assert "Environment=ARCHIVE_CACHE_ROOT=/mnt/data" in text
        assert "EnvironmentFile=-%h/.config/nwp-archive.env" in text
        assert (_flag(service, "--cache-dir") or "").startswith("${ARCHIVE_CACHE_ROOT}/")


def test_mogreps_uk_runs_two_fetch_workers() -> None:
    assert _flag("nwp-archive-mogreps.service", "--fetch-processes") == "2"


def test_each_service_has_its_own_cache_directory() -> None:
    cache_dirs = [_flag(service, "--cache-dir") for service in SERVICES]
    assert None not in cache_dirs
    assert len(set(cache_dirs)) == len(SERVICES)


def test_met_office_services_share_one_urgency_file() -> None:
    urgency_files = {_flag(service, "--backfill-urgency-file") for service in MET_OFFICE_SERVICES}
    assert len(urgency_files) == 1
    assert None not in urgency_files


def test_dwd_service_does_not_use_the_urgency_file() -> None:
    assert _flag("nwp-archive.service", "--backfill-urgency-file") is None


def test_met_office_timers_start_the_next_cycle_one_minute_after_the_last() -> None:
    for service in MET_OFFICE_SERVICES:
        timer = (DEPLOY_DIR / service.replace(".service", ".timer")).read_text()
        assert "OnUnitInactiveSec=1min" in timer
