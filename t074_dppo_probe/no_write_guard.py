"""Requirement 3: Seal all implicit writes, ban /tmp (ZMQ both ends + Ray tmp),
enforce core dump = 0, Ray 8 GiB object store with no spill, and hard-fail any checkpoint save.
"""
from __future__ import annotations

import hashlib
import os
import resource
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .constants import AF_UNIX_MAX_BYTES, RAY_OBJECT_STORE_BYTES

RAY_SOCK_SUFFIX = "/session_2099-12-31_23-59-59_999999_4194304/sockets/plasma_store"
FORBIDDEN_TMP_ROOTS = (Path("/tmp"), Path("/var/tmp"))


class CheckpointSaveForbiddenError(RuntimeError):
    """Raised immediately if any checkpoint save or export function is invoked."""


class ForbiddenPathError(RuntimeError):
    """Raised if any socket, temp dir, cache, or spill path resolves to /tmp or outside permitted roots."""


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def assert_not_tmp_path(path: Path, *, label: str = "path", permitted_roots: Sequence[Path] = ()) -> Path:
    """Reject any path under /tmp or /var/tmp, and optionally enforce permitted_roots containment."""
    raw_str = str(path)
    resolved = path.resolve(strict=False)
    for bad in FORBIDDEN_TMP_ROOTS:
        if raw_str == str(bad) or raw_str.startswith(str(bad) + "/") or _is_under(resolved, bad):
            raise ForbiddenPathError(f"{label} points to forbidden /tmp path: {path} (resolved={resolved})")
    if permitted_roots:
        if not any(_is_under(resolved, r) for r in permitted_roots):
            roots_str = ", ".join(str(r) for r in permitted_roots)
            raise ForbiddenPathError(f"{label} ({resolved}) is outside permitted roots: [{roots_str}]")
    return resolved


def disable_core_dumps() -> tuple[int, int]:
    """Enforce RLIMIT_CORE = (0, 0) (equivalent to `ulimit -c 0`) and return verified (soft, hard)."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    if soft != 0 or hard != 0:
        raise RuntimeError(f"Failed to disable core dumps: got RLIMIT_CORE=({soft}, {hard})")
    return (soft, hard)


def make_permitted_ray_tmp(
    run_dir: Path,
    *,
    permitted_parents: Sequence[Path] = (),
    max_socket_bytes: int = AF_UNIX_MAX_BYTES,
) -> Path:
    """Create a short Ray temp directory strictly inside permitted directories, NEVER falling back to /tmp.

    Replaces T-017 ``stage2_pilot.py:229`` which had ``Path('/tmp'), Path(tempfile.gettempdir())``
    in its candidate list.
    """
    candidates: list[Path] = []
    seen: set[Path] = set()
    for p in [run_dir, *permitted_parents]:
        rp = Path(p).resolve(strict=False)
        if str(rp) == "/" or rp in seen:
            continue
        seen.add(rp)
        # Strictly exclude /tmp, /var/tmp, and /dev/shm
        if any(_is_under(rp, bad) for bad in (*FORBIDDEN_TMP_ROOTS, Path("/dev/shm"))):
            continue
        candidates.append(rp)

    tag = "r" + secrets.token_hex(2)
    for parent in candidates:
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            continue
        raytmp = parent / tag
        sock_probe = str(raytmp) + RAY_SOCK_SUFFIX
        if len(sock_probe.encode("utf-8")) <= max_socket_bytes:
            assert_not_tmp_path(raytmp, label="ray_tmp")
            raytmp.mkdir(mode=0o700, exist_ok=False)
            return raytmp

    raise ForbiddenPathError(
        f"No permitted Ray temp directory fits AF_UNIX {max_socket_bytes}-byte limit "
        f"(refusing /tmp fallback; candidates={[str(c) for c in candidates]})"
    )


def build_colocate_zmq_handle(
    zmq_dir: Path,
    device_uuid: str,
    *,
    permitted_roots: Sequence[Path] = (),
    max_socket_bytes: int = AF_UNIX_MAX_BYTES,
) -> str:
    """Build deterministic IPC ZMQ socket URI inside permitted zmq_dir (used identically by sender & receiver).

    Uses a 12-hex SHA-256 digest of ``device_uuid`` so the full UNIX socket path stays strictly
    within Linux's 107-byte ``sun_path`` limit while never touching ``/tmp``.
    """
    zdir = assert_not_tmp_path(Path(zmq_dir), label="zmq_dir", permitted_roots=permitted_roots)
    zdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256(str(device_uuid).encode("utf-8")).hexdigest()[:12]
    sock_path = zdir / f"z-{digest}.sock"
    sock_str = str(sock_path)
    if len(sock_str.encode("utf-8")) > max_socket_bytes:
        raise ForbiddenPathError(
            f"ZMQ socket path exceeds {max_socket_bytes} bytes ({len(sock_str.encode('utf-8'))} B): {sock_str}"
        )
    assert_not_tmp_path(sock_path, label="zmq_socket", permitted_roots=permitted_roots)
    return f"ipc://{sock_str}"


def select_zmq_dir(run_dir: Path, raytmp: Path, *, permitted_roots: Sequence[Path] = ()) -> Path:
    """Pick `<run_dir>/z` if short enough for AF_UNIX, else `<raytmp>/z` (both strictly non-/tmp)."""
    dummy_len = len("/z-0123456789ab.sock")
    for cand in (Path(run_dir) / "z", Path(raytmp) / "z"):
        resolved = assert_not_tmp_path(cand, label="zmq_dir_candidate", permitted_roots=permitted_roots)
        if len(str(resolved).encode("utf-8")) + dummy_len <= AF_UNIX_MAX_BYTES:
            resolved.mkdir(mode=0o700, parents=True, exist_ok=True)
            return resolved
    raise ForbiddenPathError(f"Neither {run_dir}/z nor {raytmp}/z fits {AF_UNIX_MAX_BYTES}-byte AF_UNIX limit")


@dataclass(frozen=True)
class IsolatedRunLayout:
    """All permitted directories for a single zero-checkpoint probe run."""

    run_dir: Path
    raytmp: Path
    zmq_dir: Path
    tmp_dir: Path
    cache_dir: Path
    triton_cache_dir: Path
    inductor_cache_dir: Path
    hf_home: Path
    vllm_cache_root: Path
    xdg_cache_home: Path
    hydra_dir: Path
    logs_dir: Path
    conversations_dir: Path
    queue_metrics_dir: Path
    spill_forbidden_dir: Path

    def all_managed_dirs(self) -> tuple[Path, ...]:
        return (
            self.run_dir,
            self.raytmp,
            self.zmq_dir,
            self.tmp_dir,
            self.cache_dir,
            self.triton_cache_dir,
            self.inductor_cache_dir,
            self.hf_home,
            self.vllm_cache_root,
            self.xdg_cache_home,
            self.hydra_dir,
            self.logs_dir,
            self.conversations_dir,
            self.queue_metrics_dir,
            self.spill_forbidden_dir,
        )


def prepare_isolated_layout(
    run_dir: Path,
    *,
    permitted_ray_parents: Sequence[Path] = (),
    create_dirs: bool = True,
) -> IsolatedRunLayout:
    """Create and validate all non-/tmp task-local directories."""
    rdir = assert_not_tmp_path(Path(run_dir), label="run_dir")
    if create_dirs:
        rdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    raytmp = make_permitted_ray_tmp(rdir, permitted_parents=permitted_ray_parents)
    permitted_roots = tuple(dict.fromkeys([rdir, raytmp, *(Path(p).resolve(strict=False) for p in permitted_ray_parents)]))
    zmq_dir = select_zmq_dir(rdir, raytmp, permitted_roots=permitted_roots)

    layout = IsolatedRunLayout(
        run_dir=rdir,
        raytmp=raytmp,
        zmq_dir=zmq_dir,
        tmp_dir=rdir / "tmp",
        cache_dir=rdir / "cache",
        triton_cache_dir=rdir / "cache" / "triton",
        inductor_cache_dir=rdir / "cache" / "inductor",
        hf_home=rdir / "cache" / "hf",
        vllm_cache_root=rdir / "cache" / "vllm",
        xdg_cache_home=rdir / "cache" / "xdg",
        hydra_dir=rdir / "hydra",
        logs_dir=rdir / "logs",
        conversations_dir=rdir / "conversations",
        queue_metrics_dir=rdir / "queue-metrics",
        spill_forbidden_dir=rdir / "ray_spill_forbidden",
    )
    if create_dirs:
        for d in layout.all_managed_dirs():
            assert_not_tmp_path(d, label="managed_dir")
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Lock spill directory read-only (0500) so any unexpected Ray spill fails closed immediately
        os.chmod(layout.spill_forbidden_dir, 0o500)
    return layout


def build_isolated_env(
    layout: IsolatedRunLayout,
    *,
    base_env: Optional[Mapping[str, str]] = None,
    cpu_threads: int = 32,
) -> dict[str, str]:
    """Build environment variables pinning ALL temp, cache, socket, Hydra, log, and conversation paths."""
    env = dict(base_env if base_env is not None else os.environ)
    env.update(
        {
            "TMPDIR": str(layout.tmp_dir),
            "TEMP": str(layout.tmp_dir),
            "TMP": str(layout.tmp_dir),
            "RAY_TMPDIR": str(layout.raytmp),
            "T074_ZMQ_DIR": str(layout.zmq_dir),
            "T074_PERMITTED_ROOT": str(layout.run_dir),
            "T074_RAY_TMP": str(layout.raytmp),
            "TRITON_CACHE_DIR": str(layout.triton_cache_dir),
            "TORCHINDUCTOR_CACHE_DIR": str(layout.inductor_cache_dir),
            "HF_HOME": str(layout.hf_home),
            "VLLM_CACHE_ROOT": str(layout.vllm_cache_root),
            "XDG_CACHE_HOME": str(layout.xdg_cache_home),
            "HYDRA_FULL_ERROR": "1",
            "EDUARDO_CONV_DIR": str(layout.conversations_dir),
            "EDU_QUEUE_METRICS_DIR": str(layout.queue_metrics_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "T074_TARGET_CPU_THREADS": str(int(cpu_threads)),
            "OMP_NUM_THREADS": str(int(cpu_threads)),
            "MKL_NUM_THREADS": str(int(cpu_threads)),
            "OPENBLAS_NUM_THREADS": str(int(cpu_threads)),
            "NUMEXPR_NUM_THREADS": str(int(cpu_threads)),
            "TORCH_NUM_THREADS": str(int(cpu_threads)),
            "RAY_OBJECT_STORE_MEMORY": str(RAY_OBJECT_STORE_BYTES),
        }
    )
    for key in (
        "TMPDIR",
        "TEMP",
        "TMP",
        "RAY_TMPDIR",
        "T074_ZMQ_DIR",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "HF_HOME",
        "VLLM_CACHE_ROOT",
        "XDG_CACHE_HOME",
        "EDUARDO_CONV_DIR",
        "EDU_QUEUE_METRICS_DIR",
    ):
        assert_not_tmp_path(Path(env[key]), label=f"env[{key}]")
    if env["EDUARDO_CONV_DIR"] == "/dev/null":
        raise ForbiddenPathError("EDUARDO_CONV_DIR must never be /dev/null (Worker Notice #20)")
    return env


def patch_verl_zmq_both_ends(
    zmq_dir: Path,
    *,
    permitted_roots: Sequence[Path] = (),
    server_adapter_cls: Any = None,
    worker_ext_cls: Any = None,
) -> dict[str, Any]:
    """Patch BOTH sender (vllm_rollout.py:98) and receiver (vllm_rollout/utils.py:236) ZMQ paths.

    Accepts optional class overrides for pure-CPU synthetic unit testing without importing vLLM/verl.
    """
    zdir = assert_not_tmp_path(Path(zmq_dir), label="zmq_dir", permitted_roots=permitted_roots)
    patched: dict[str, Any] = {"zmq_dir": str(zdir), "sender_patched": False, "receiver_patched": False}

    # 1. Sender: verl.workers.rollout.vllm_rollout.vllm_rollout.ServerAdapter.__init__ (L98)
    if server_adapter_cls is None:
        try:
            from verl.workers.rollout.vllm_rollout.vllm_rollout import ServerAdapter as server_adapter_cls
        except Exception:
            server_adapter_cls = None

    if server_adapter_cls is not None:
        orig_init = server_adapter_cls.__init__
        if not getattr(orig_init, "_t074_zmq_patched", False):
            def _patched_init(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                dev_uuid = getattr(self, "device_uuid", None)
                if not dev_uuid:
                    raise RuntimeError("ServerAdapter missing device_uuid after __init__")
                self.zmq_handle = build_colocate_zmq_handle(
                    zdir, dev_uuid, permitted_roots=permitted_roots
                )
            _patched_init._t074_zmq_patched = True  # type: ignore[attr-defined]
            server_adapter_cls.__init__ = _patched_init
        patched["sender_patched"] = True

    # 2. Receiver: verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension._get_zmq_handle (L236)
    if worker_ext_cls is None:
        try:
            from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension as worker_ext_cls
        except Exception:
            worker_ext_cls = None

    if worker_ext_cls is not None:
        orig_get = worker_ext_cls._get_zmq_handle
        if not getattr(orig_get, "_t074_zmq_patched", False):
            def _patched_get_zmq_handle(self) -> str:
                if not hasattr(self, "device_uuid") or not self.device_uuid:
                    from verl.workers.rollout.vllm_rollout.utils import get_device_uuid
                    self.device_uuid = get_device_uuid(self.device.index)
                return build_colocate_zmq_handle(
                    zdir, self.device_uuid, permitted_roots=permitted_roots
                )
            _patched_get_zmq_handle._t074_zmq_patched = True  # type: ignore[attr-defined]
            worker_ext_cls._get_zmq_handle = _patched_get_zmq_handle
        patched["receiver_patched"] = True

    return patched


def _forbid_checkpoint_save(*args, **kwargs):
    raise CheckpointSaveForbiddenError(
        "Checkpoint saving is strictly forbidden in T-074 Inbox #34 zero-checkpoint probe."
    )


def install_checkpoint_save_traps(
    *,
    trainer_cls: Any = None,
    fsdp_ckpt_cls: Any = None,
    base_ckpt_cls: Any = None,
) -> dict[str, bool]:
    """Wrap/override checkpoint-saving methods so ANY call raises CheckpointSaveForbiddenError."""
    status = {"trainer_trapped": False, "fsdp_ckpt_trapped": False, "base_ckpt_trapped": False}

    if trainer_cls is None:
        try:
            from verl.trainer.ppo.ray_trainer import RayPPOTrainer as trainer_cls
        except Exception:
            trainer_cls = None
    if trainer_cls is not None:
        trainer_cls._save_checkpoint = _forbid_checkpoint_save
        status["trainer_trapped"] = True

    if fsdp_ckpt_cls is None:
        try:
            from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager as fsdp_ckpt_cls
        except Exception:
            fsdp_ckpt_cls = None
    if fsdp_ckpt_cls is not None:
        fsdp_ckpt_cls.save_checkpoint = _forbid_checkpoint_save
        status["fsdp_ckpt_trapped"] = True

    if base_ckpt_cls is None:
        try:
            from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager as base_ckpt_cls
        except Exception:
            base_ckpt_cls = None
    if base_ckpt_cls is not None:
        base_ckpt_cls.save_checkpoint = _forbid_checkpoint_save
        status["base_ckpt_trapped"] = True

    return status


def measure_dir_bytes(path: Path) -> int:
    """Recursively sum regular file sizes under path (0 if missing)."""
    p = Path(path)
    if not p.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(p):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if fpath.is_file() and not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                pass
    return total


def detect_unauthorized_checkpoint_artifacts(run_dir: Path) -> list[str]:
    """Scan run_dir for any forbidden checkpoint or export artifacts."""
    found: list[str] = []
    rdir = Path(run_dir)
    if not rdir.exists():
        return found
    for root, dirs, files in os.walk(rdir):
        rel_root = Path(root).relative_to(rdir)
        for d in dirs:
            if d.startswith("global_step_") or d in ("checkpoints", "exports") or d.startswith(".export-staging-"):
                found.append(str(rel_root / d))
        for f in files:
            if (
                f.startswith("model_world_size_")
                or f.startswith("optim_world_size_")
                or f.startswith("extra_state_world_size_")
                or f.endswith(".safetensors")
                or f == "latest_checkpointed_iteration.txt"
            ):
                found.append(str(rel_root / f))
    return sorted(found)


def detect_tmp_colocate_sockets(tmp_root: Path = Path("/tmp")) -> list[str]:
    """Check if any unauthorized rl-colocate-zmq-*.sock files exist under /tmp."""
    if not tmp_root.is_dir():
        return []
    hits: list[str] = []
    try:
        for entry in tmp_root.iterdir():
            if entry.name.startswith("rl-colocate-zmq-") and entry.name.endswith(".sock"):
                hits.append(str(entry))
    except OSError:
        pass
    return sorted(hits)


def cleanup_ephemeral_dirs(layout: IsolatedRunLayout) -> dict[str, Any]:
    """Clean ephemeral scratch (raytmp, zmq_dir, tmp_dir, caches) while preserving logs/metrics/conversations."""
    pre_cleanup_bytes = {
        "tmp_bytes": measure_dir_bytes(layout.tmp_dir),
        "cache_bytes": measure_dir_bytes(layout.cache_dir),
        "raytmp_bytes": measure_dir_bytes(layout.raytmp),
        "zmq_bytes": measure_dir_bytes(layout.zmq_dir),
    }
    pre_cleanup_bytes["total_ephemeral_bytes"] = sum(pre_cleanup_bytes.values())

    cleaned: list[str] = []
    for target in (layout.raytmp, layout.zmq_dir, layout.tmp_dir, layout.cache_dir):
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            cleaned.append(str(target))

    if layout.spill_forbidden_dir.exists():
        try:
            os.chmod(layout.spill_forbidden_dir, 0o700)
            spill_files = list(layout.spill_forbidden_dir.rglob("*"))
        except OSError:
            spill_files = []
    else:
        spill_files = []

    post_cleanup_bytes = (
        measure_dir_bytes(layout.tmp_dir)
        + measure_dir_bytes(layout.cache_dir)
        + measure_dir_bytes(layout.raytmp)
        + measure_dir_bytes(layout.zmq_dir)
    )
    return {
        "pre_cleanup": pre_cleanup_bytes,
        "post_cleanup_ephemeral_bytes": post_cleanup_bytes,
        "cleaned_paths": cleaned,
        "spill_files_detected": [str(p) for p in spill_files],
        "unauthorized_checkpoints": detect_unauthorized_checkpoint_artifacts(layout.run_dir),
    }


def install_worker_guards() -> dict[str, Any]:
    """Ray ``worker_process_setup_hook`` entry installed on every Ray worker process.

    1. Disables core dumps (RLIMIT_CORE = 0).
    2. Patches BOTH ends of veRL vLLM colocate ZMQ sockets to T074_ZMQ_DIR.
    3. Installs checkpoint-save hard-fail traps.
    4. Overrides Ray's default OMP_NUM_THREADS=1 / torch single-thread throttle.
    """
    from .cpu_numa import apply_and_record_cpu_threads

    rlimit_core = disable_core_dumps()
    zmq_dir_env = os.environ.get("T074_ZMQ_DIR")
    permitted_roots: list[Path] = []
    for env_key in ("T074_PERMITTED_ROOT", "T074_RAY_TMP"):
        v = os.environ.get(env_key)
        if v:
            permitted_roots.append(Path(v))
    zmq_info = (
        patch_verl_zmq_both_ends(Path(zmq_dir_env), permitted_roots=permitted_roots)
        if zmq_dir_env
        else {"skipped": "T074_ZMQ_DIR_unset"}
    )
    ckpt_info = install_checkpoint_save_traps()
    target_threads = int(os.environ.get("T074_TARGET_CPU_THREADS", "32"))
    cpu_info = apply_and_record_cpu_threads(target_threads=target_threads, min_threads=1)
    return {
        "rlimit_core": rlimit_core,
        "zmq_patch": zmq_info,
        "checkpoint_traps": ckpt_info,
        "cpu_threads": cpu_info,
    }
