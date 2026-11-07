"""OSWorld's VM provider, running QEMU directly.

OSWorld's ``docker`` provider starts a container whose entry point runs QEMU on
the OSWorld image. Inside a container that is itself a podman container (the
vLLM one: no container runtime, no ``/dev/kvm`` on a p5en) that cannot work, so
this provider runs ``qemu-system-x86_64`` itself, in the same container, on the
same ``Ubuntu.qcow2`` and with the same guest ports. ``osworld.py --qemu``
installs it in place of the ``docker`` provider; the image is still found and
downloaded by OSWorld's own ``DockerVMManager``.

Each VM is a copy-on-write overlay on the shared, never-written base image, so
starting one costs no copy of the 22 GiB image and a stopped VM leaves nothing
behind but its log (what ``docker`` gives: a clean guest at every start).
Networking is QEMU's user mode (no root, no bridge): the host's ports go to the
guest's 5000 (OSWorld's server), 9222 (Chrome) and 8080 (VLC), the same three
ports OSWorld's docker provider forwards when the container may not use
``NET_ADMIN``. The guest's VNC port is not forwarded; OSWorld only reports it.

Without KVM the guest runs under QEMU's software emulation (TCG), which is slow
but the same guest: the accessibility trees the model reads are real, and the
time the VM takes is not what the simulator is given (see ``osworld.py``).

Settings, from the environment:

    OSWORLD_QEMU_CPUS          vCPUs per VM (4, as OSWorld's docker provider)
    OSWORLD_QEMU_MEM           RAM per VM (4G)
    OSWORLD_QEMU_ACCEL         auto (kvm when /dev/kvm is usable, else tcg), kvm, tcg
    OSWORLD_QEMU_BOOT_TIMEOUT  seconds to wait for the guest's server (300 with
                               KVM, 1800 without)
    OSWORLD_QEMU_DIR           overlays and VM logs (<tmp>/osworld-qemu)
    OSWORLD_QEMU_BIN           the emulator (qemu-system-x86_64)
"""

from __future__ import annotations

import fcntl
import logging
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import requests
from desktop_env.providers.base import Provider

logger = logging.getLogger("desktopenv.providers.qemu.QemuProvider")
logger.setLevel(logging.INFO)

# Where the guest listens, in the order of get_ip_address's fields (VNC unused).
SERVER_PORT = 5000
CHROMIUM_PORT = 9222
VLC_PORT = 8080
# What the host side starts looking from, as OSWorld's docker provider does.
FIRST_PORTS = {"server": 5000, "chromium": 9222, "vnc": 8006, "vlc": 8080}

POLL_INTERVAL = 3
STOP_GRACE = 15


def _free_port(start: int, taken: set[int]) -> int:
    """The first port from ``start`` that nothing listens on and ``taken`` lacks."""
    for port in range(start, 65535):
        if port in taken:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise RuntimeError(f"no free port from {start} up")


def _kvm_usable() -> bool:
    return os.access("/dev/kvm", os.R_OK | os.W_OK)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class QemuProvider(Provider):
    def __init__(self, region: str | None = None):
        super().__init__(region)
        self.cpus = int(os.environ.get("OSWORLD_QEMU_CPUS", "4"))
        self.memory = os.environ.get("OSWORLD_QEMU_MEM", "4G")
        accel = os.environ.get("OSWORLD_QEMU_ACCEL", "auto")
        if accel not in ("auto", "kvm", "tcg"):
            raise ValueError(f"OSWORLD_QEMU_ACCEL must be auto, kvm or tcg, not {accel!r}")
        self.accel = ("kvm" if _kvm_usable() else "tcg") if accel == "auto" else accel
        if self.accel == "kvm" and not _kvm_usable():
            raise RuntimeError("OSWORLD_QEMU_ACCEL=kvm but /dev/kvm is not usable")
        self.boot_timeout = float(os.environ.get(
            "OSWORLD_QEMU_BOOT_TIMEOUT", "300" if self.accel == "kvm" else "1800"))
        self.binary = os.environ.get("OSWORLD_QEMU_BIN", "qemu-system-x86_64")
        self.work_dir = Path(os.environ.get(
            "OSWORLD_QEMU_DIR", Path(tempfile.gettempdir()) / "osworld-qemu"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.work_dir / "ports.lock"
        self.process: subprocess.Popen | None = None
        self.overlay: Path | None = None
        self.log_path: Path | None = None
        self.ports: dict[str, int] | None = None
        self._remove_stale_overlays()
        if self.accel == "tcg":
            logger.warning("no usable /dev/kvm: the VM runs under software emulation "
                           "(slow; boot timeout %.0f s)", self.boot_timeout)

    # -- Provider interface -------------------------------------------------

    def start_emulator(self, path_to_vm: str, headless: bool, os_type: str = "Ubuntu"):
        if os_type != "Ubuntu":
            raise NotImplementedError("the QEMU provider runs OSWorld's Ubuntu image only")
        if self.process is not None:
            raise RuntimeError("this provider already runs a VM")
        base = Path(path_to_vm).resolve()
        if not base.is_file():
            raise FileNotFoundError(f"the VM image {base} does not exist")
        stamp = f"{os.getpid()}-{time.time_ns()}"
        self.overlay = self.work_dir / f"overlay-{stamp}.qcow2"
        self.log_path = self.work_dir / f"vm-{stamp}.log"
        subprocess.run(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2",
                        "-b", str(base), str(self.overlay)], check=True)
        try:
            # One VM at a time chooses its ports, until QEMU has bound them.
            with open(self.lock_path, "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.ports = self._allocate_ports()
                self.process = self._launch()
                self._wait_for_ports()
            self._wait_for_guest()
        except BaseException:
            self.stop_emulator(path_to_vm)
            raise
        logger.info("VM up: server %d, chromium %d, vlc %d (log %s)",
                    self.ports["server"], self.ports["chromium"], self.ports["vlc"],
                    self.log_path)

    def get_ip_address(self, path_to_vm: str) -> str:
        if self.ports is None:
            raise RuntimeError("VM not started - ports not allocated")
        # The format DesktopEnv splits: host:server:chromium:vnc:vlc. 127.0.0.1 and
        # not localhost: the forwards listen on IPv4 only.
        p = self.ports
        return f"127.0.0.1:{p['server']}:{p['chromium']}:{p['vnc']}:{p['vlc']}"

    def save_state(self, path_to_vm: str, snapshot_name: str):
        raise NotImplementedError("Snapshots not available for the QEMU provider")

    def revert_to_snapshot(self, path_to_vm: str, snapshot_name: str):
        # A VM is a fresh overlay at every start, so reverting is stopping it;
        # DesktopEnv starts the next one itself.
        self.stop_emulator(path_to_vm)

    def stop_emulator(self, path_to_vm: str, region=None, *args, **kwargs):
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            logger.info("Stopping VM...")
            process.terminate()
            try:
                process.wait(timeout=STOP_GRACE)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if self.overlay is not None:
            self.overlay.unlink(missing_ok=True)
        self.overlay = None
        self.ports = None

    # -- the emulator -------------------------------------------------------

    def command(self, ports: dict[str, int]) -> list[str]:
        """The QEMU command line for one VM on these host ports."""
        forwards = ",".join(f"hostfwd=tcp:127.0.0.1:{ports[name]}-:{guest}"
                            for name, guest in (("server", SERVER_PORT),
                                                ("chromium", CHROMIUM_PORT),
                                                ("vlc", VLC_PORT)))
        accel = "kvm" if self.accel == "kvm" else "tcg,thread=multi"
        return [
            self.binary,
            "-machine", "q35", "-accel", accel,
            "-cpu", "host" if self.accel == "kvm" else "max",
            "-smp", str(self.cpus), "-m", self.memory,
            "-drive", f"file={self.overlay},if=virtio,format=qcow2",
            "-netdev", f"user,id=net0,{forwards}",
            "-device", "virtio-net-pci,netdev=net0",
            "-vga", "std", "-display", "none", "-monitor", "none",
            "-serial", f"file:{self.log_path}",
        ]

    def _allocate_ports(self) -> dict[str, int]:
        ports: dict[str, int] = {}
        for name, start in FIRST_PORTS.items():
            ports[name] = _free_port(start, set(ports.values()))
        return ports

    def _launch(self) -> subprocess.Popen:
        command = self.command(self.ports)
        logger.info("Starting VM: %s", " ".join(command))
        # QEMU's own messages go next to the guest's serial output.
        stderr = open(self.log_path.with_suffix(".qemu.log"), "w")
        # Same process group as the harness: a signal sent to the group reaches it.
        return subprocess.Popen(command, stdout=stderr, stderr=stderr,
                                stdin=subprocess.DEVNULL)

    def _wait_for_ports(self, timeout: float = 30.0) -> None:
        """Return once QEMU listens on the forwarded ports, so the next VM's search sees them."""
        deadline = time.time() + timeout
        names = ("server", "chromium", "vlc")
        while time.time() < deadline:
            self._check_alive()
            bound = 0
            for name in names:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    bound += probe.connect_ex(("127.0.0.1", self.ports[name])) == 0
            if bound == len(names):
                return
            time.sleep(0.2)
        raise TimeoutError(f"QEMU did not listen on its forwarded ports; see {self.log_path}")

    def _check_alive(self) -> None:
        code = self.process.poll()
        if code is not None:
            qemu_log = self.log_path.with_suffix(".qemu.log")
            tail = qemu_log.read_text()[-2000:] if qemu_log.exists() else ""
            raise RuntimeError(f"QEMU exited with code {code}: {tail}")

    def _wait_for_guest(self) -> None:
        """Wait for the guest's server to answer, as OSWorld's docker provider does."""
        deadline = time.time() + self.boot_timeout
        url = f"http://127.0.0.1:{self.ports['server']}/screenshot"
        while time.time() < deadline:
            self._check_alive()
            try:
                if requests.get(url, timeout=(10, 10)).status_code == 200:
                    return
            except requests.RequestException:
                pass
            logger.info("Checking if virtual machine is ready...")
            time.sleep(POLL_INTERVAL)
        raise TimeoutError(f"the VM did not answer in {self.boot_timeout:.0f} s; "
                           f"see {self.log_path}")

    def _remove_stale_overlays(self) -> None:
        """Delete overlays of processes that are gone (a killed run does not clean up)."""
        for path in self.work_dir.glob("overlay-*.qcow2"):
            pid = int(path.name.split("-")[1])
            if pid != os.getpid() and not _pid_alive(pid):
                path.unlink(missing_ok=True)


def create_vm_manager_and_provider(region=None, use_proxy: bool = False):
    """What ``desktop_env.providers.create_vm_manager_and_provider`` returns for ``docker``."""
    from desktop_env.providers.docker.manager import DockerVMManager

    return DockerVMManager(), QemuProvider(region)
