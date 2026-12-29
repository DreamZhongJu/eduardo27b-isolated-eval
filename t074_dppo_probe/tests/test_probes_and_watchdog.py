"""Single-process units: parameter accounting, clip norm, advantages, CPU AdamW, watchdog thresholds, quota and
nvidia-smi parsers, read-only EduardoRL version check, pinned-memory and sync-peak recomputation.
"""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest
import torch

from t074_dppo_probe.constants import (
    GPU_MEM_STOP_MIB,
    HARD_LIMIT_S,
    MEM_AVAILABLE_MIN_GIB,
    QUOTA_SOFT_LIMIT_GIB,
    RELEASE_DEADLINE_S,
    STEP_DURATION_STOP_S,
    TMP_WRITE_STOP_BYTES,
)
from t074_dppo_probe.resource_watchdog import (
    OneHzResourceWatchdog,
    ResourceSnapshot,
    ResourceThresholdStopError,
    WatchdogLimits,
    assert_all_8_gpus_empty,
    check_eduardorl_version_readonly,
    evaluate_snapshot_thresholds,
    parse_nvidia_smi_apps,
    parse_nvidia_smi_mem,
    parse_personal_quota_gib,
)
from t074_dppo_probe.verification_probes import (
    GradClipVerificationError,
    NonFiniteOrSkippedUpdateError,
    ProbeStopError,
    ZeroAdvantageStop,
    caching_host_allocator_round_bytes,
    check_minibatch_advantages,
    estimate_fsdp2_cpu_offload_ram_gib,
    estimate_weight_sync_peak_gib,
    independent_grad_l2_norm_fp64,
    inspect_model_parameters,
    snapshot_fp32_param_samples,
    verify_cpu_adamw_update,
    verify_first_clip_grad_norm,
)


def test_parameter_accounting_vision_separated_and_lora_rejected():
    p_lang = torch.nn.Parameter(torch.randn(8, 8))
    p_vis = torch.nn.Parameter(torch.randn(4, 4))
    p_lang.grad = torch.ones_like(p_lang) * 0.1
    # Pure-text backward: vision tower unfrozen (requires_grad=True), but receives NO grad
    p_vis.grad = None

    info = inspect_model_parameters([
        ("model.language_model.layers.0.weight", p_lang),
        ("model.visual.blocks.0.weight", p_vis),
    ])
    assert info["total_params"] == 80
    assert info["trainable_params"] == 80
    assert info["trainable_lang_params"] == 64
    assert info["trainable_vision_params"] == 16
    assert info["grad_bearing_params"] == 64
    assert info["grad_bearing_lang_params"] == 64
    assert info["grad_bearing_vision_params"] == 0
    assert info["lora_params"] == 0

    # Any LoRA param triggers hard stop
    p_lora = torch.nn.Parameter(torch.randn(2, 2))
    with pytest.raises(ProbeStopError) as exc_info:
        inspect_model_parameters([("base_model.lora_A.weight", p_lora)])
    assert exc_info.value.reason_code == "forbidden_lora_detected"

    # Non-finite grad triggers hard stop
    p_lang.grad[0, 0] = float("nan")
    with pytest.raises(NonFiniteOrSkippedUpdateError):
        inspect_model_parameters([("model.language_model.layers.0.weight", p_lang)])


def test_zero_advantage_stops_as_not_verified_without_framework_failure():
    ok = check_minibatch_advantages([0.2, -0.2, 0.0, 0.1], step=1, rank_minibatch_size=2, expected_lessons=2)
    assert [m["nonzero_advantage_elements"] for m in ok] == [2, 1]

    with pytest.raises(ZeroAdvantageStop) as exc_info:
        check_minibatch_advantages([0.1, 0.1, 0.0, 0.0], step=1, rank_minibatch_size=2, expected_lessons=2)
    assert exc_info.value.reason_code == "not_verified_zero_advantage"
    assert exc_info.value.framework_failed is False
    assert "没验到" in str(exc_info.value)

    with pytest.raises(NonFiniteOrSkippedUpdateError):
        check_minibatch_advantages([0.1, float("inf")], step=1, rank_minibatch_size=2, expected_lessons=2)


def test_first_clip_independent_norm_pass_and_mismatch_stop():
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(16, 16))
    p2 = torch.nn.Parameter(torch.randn(16, 16))
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)

    ind_norm = independent_grad_l2_norm_fp64([p1, p2])
    fw_norm = float(torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=1.0).item())
    res = verify_first_clip_grad_norm(framework_norm=fw_norm, independent_norm=ind_norm)
    assert res["passed"] is True
    assert res["rel_diff"] < 1e-5

    # Mismatch beyond locked rtol=1e-4 / atol=1e-6 stops immediately
    with pytest.raises(GradClipVerificationError) as exc_info:
        verify_first_clip_grad_norm(framework_norm=ind_norm * 1.05, independent_norm=ind_norm)
    assert exc_info.value.reason_code == "clip_norm_mismatch"

    # Non-finite or zero norm stops immediately
    with pytest.raises(GradClipVerificationError):
        verify_first_clip_grad_norm(framework_norm=float("nan"), independent_norm=ind_norm)
    with pytest.raises(GradClipVerificationError):
        verify_first_clip_grad_norm(framework_norm=0.0, independent_norm=0.0)


def test_cpu_adamw_moments_fp32_delta_and_skipped_update_detection():
    torch.manual_seed(42)
    p = torch.nn.Parameter(torch.randn(32, 32, dtype=torch.float32))
    opt = torch.optim.AdamW([p], lr=1e-6, betas=(0.9, 0.95), eps=1e-15)
    named = [("model.language_model.layers.0.weight", p)]

    # Skipped update detection (before any step)
    pre_snap = snapshot_fp32_param_samples(named)
    with pytest.raises(NonFiniteOrSkippedUpdateError) as exc_info:
        verify_cpu_adamw_update(optimizer=opt, named_parameters=named, pre_snapshot=pre_snap, expected_step_count=1)
    assert exc_info.value.reason_code == "skipped_update_no_optimizer_state"

    # Real CPU AdamW step at lr=1e-6
    p.grad = torch.randn_like(p)
    opt.step()
    info = verify_cpu_adamw_update(optimizer=opt, named_parameters=named, pre_snapshot=pre_snap, expected_step_count=1)
    assert info["moments_on_cpu"] is True
    assert info["moments_finite"] is True
    assert info["nonzero_exp_avg_tensors"] == 1
    assert info["nonzero_exp_avg_sq_tensors"] == 1
    assert info["optimizer_step_count"] == 1
    assert info["changed_fp32_elements"] > 0
    assert "lr=1e-6" in info["bf16_note"]

    # Wrong expected step count catches skipped update on subsequent step
    with pytest.raises(NonFiniteOrSkippedUpdateError):
        verify_cpu_adamw_update(optimizer=opt, named_parameters=named, pre_snapshot=pre_snap, expected_step_count=2)

    # Non-CPU moment check (simulated via lightweight fake tensor object with device.type == "cuda")
    fake_cuda = SimpleNamespace(device=SimpleNamespace(type="cuda"))
    bad_opt = SimpleNamespace(state={p: {"exp_avg": fake_cuda, "exp_avg_sq": fake_cuda, "step": 1}})
    with pytest.raises(ProbeStopError) as exc_dev:
        verify_cpu_adamw_update(optimizer=bad_opt, named_parameters=named, pre_snapshot=pre_snap, expected_step_count=1)
    assert exc_dev.value.reason_code == "adamw_moment_not_on_cpu"


def _healthy_snapshot(**overrides) -> ResourceSnapshot:
    base = dict(
        elapsed_s=600.0,
        step_elapsed_s=300.0,
        gpu_used_mib={i: 40_000 for i in range(8)},
        mem_available_gib=250.0,
        tmp_write_bytes=100 * 1024 * 1024,
        quota_used_gib=293.5,
        quota_soft_gib=300.0,
        quota_over_soft=False,
        unauthorized_tmp_sockets=[],
    )
    base.update(overrides)
    return ResourceSnapshot(**base)


@pytest.mark.parametrize(
    "overrides,expected_code",
    [
        ({"gpu_used_mib": {0: GPU_MEM_STOP_MIB, 1: 1000}}, "gpu_mem_threshold_exceeded"),
        ({"mem_available_gib": MEM_AVAILABLE_MIN_GIB - 0.1}, "host_mem_below_floor"),
        ({"tmp_write_bytes": TMP_WRITE_STOP_BYTES}, "tmp_write_threshold_exceeded"),
        ({"unauthorized_tmp_sockets": ["/tmp/rl-colocate-zmq-abc.sock"]}, "unauthorized_tmp_socket_write"),
        ({"quota_used_gib": QUOTA_SOFT_LIMIT_GIB, "quota_over_soft": False}, "quota_soft_limit_breached"),
        ({"quota_used_gib": 295.0, "quota_over_soft": True}, "quota_soft_limit_breached"),
        ({"step_elapsed_s": STEP_DURATION_STOP_S}, "step_duration_exceeded"),
        ({"elapsed_s": RELEASE_DEADLINE_S}, "release_105m_deadline_reached"),
        ({"elapsed_s": HARD_LIMIT_S}, "hard_120m_limit_exceeded"),
    ],
)
def test_watchdog_triggers_every_locked_stop_threshold(overrides, expected_code):
    assert evaluate_snapshot_thresholds(_healthy_snapshot()) is None
    breach = evaluate_snapshot_thresholds(_healthy_snapshot(**overrides))
    assert breach is not None
    assert breach[0] == expected_code

    wd = OneHzResourceWatchdog(sample_fn=lambda: _healthy_snapshot(**overrides), limits=WatchdogLimits())
    wd.sample_once()
    with pytest.raises(ResourceThresholdStopError) as exc_info:
        wd.check_or_raise()
    assert exc_info.value.reason_code == expected_code


def test_quota_and_nvidia_smi_parsers():
    # Real Pro 5000 /dev/nvme1n1 row + wrapped row + over-soft *
    q1 = "Disk quotas for user zhujie (uid 1000):\nFilesystem blocks quota limit\n/dev/nvme1n1 307744784 314572800 524288000 0 0 0\n"
    p1 = parse_personal_quota_gib(q1)
    assert p1["quota_fs"] == "/dev/nvme1n1"
    assert abs(p1["quota_used_gib"] - 293.488) < 0.01
    assert p1["quota_over_soft"] is False

    q_star = "Filesystem blocks quota limit\n/dev/nvme1n1\n  315000000* 314572800 524288000\n"
    p_star = parse_personal_quota_gib(q_star)
    assert p_star["quota_over_soft"] is True

    mem = parse_nvidia_smi_mem("\n".join(f"{i}, 0" for i in range(8)))
    apps = parse_nvidia_smi_apps("")
    ok = assert_all_8_gpus_empty({"by_gpu_mib": mem, "apps": apps, "app_count": 0})
    assert ok["all_empty"] is True

    mem_busy = dict(mem)
    mem_busy[3] = 512
    with pytest.raises(ResourceThresholdStopError):
        assert_all_8_gpus_empty({"by_gpu_mib": mem_busy, "apps": apps, "app_count": 0})


def test_req7_eduardorl_readonly_version_check_no_autoswitch(tmp_path):
    repo = tmp_path / "EduardoRL"
    for rel in (
        "eduardo/reward_function.py",
        "eduardo/eduardo_interaction.py",
        "eduardo/eduardo_agent_loop.py",
        "eduardo/metrics/correctness.py",
        "eduardo/configs/eduardo_base.yaml",
        "eduardo/configs/user.yaml",
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# stub\n", encoding="utf-8")

    # No .git and no git binary -> not verifiable, so it fails closed and never auto-switches
    r_nogit = check_eduardorl_version_readonly(repo, expected_commit="a" * 40, git_bin="")
    assert r_nogit["status"] == "head_unavailable_core_files_present"
    assert r_nogit["auto_switched"] is False
    assert r_nogit["ok"] is False

    # Detached .git/HEAD mismatch -> fails read-only check WITHOUT modifying HEAD
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("b" * 40 + "\n", encoding="utf-8")
    r_bad = check_eduardorl_version_readonly(repo, expected_commit="a" * 40, git_bin="")
    assert r_bad["status"] == "commit_mismatch"
    assert r_bad["ok"] is False
    assert r_bad["auto_switched"] is False
    assert (repo / ".git" / "HEAD").read_text(encoding="utf-8").strip() == "b" * 40

    # Matching .git/HEAD -> matched
    (repo / ".git" / "HEAD").write_text("a" * 40 + "\n", encoding="utf-8")
    r_ok = check_eduardorl_version_readonly(repo, expected_commit="a" * 40, git_bin="")
    assert r_ok["status"] == "matched"
    assert r_ok["ok"] is True


def _fake_eduardorl(root):
    for rel in ("reward_function.py", "eduardo_interaction.py", "eduardo_agent_loop.py", "metrics/correctness.py",
                "configs/eduardo_base.yaml", "configs/user.yaml"):
        p = root / "eduardo" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# fake content\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("case", ["no_git_command", "git_rc_-127", "git_missing_at_path", "git_times_out",
                                  "real_git_no_repo", "head_not_text", "dangling_ref", "empty_ref"])
def test_m2_unreadable_head_fails_closed(tmp_path, monkeypatch, case):
    repo, git_bin = _fake_eduardorl(tmp_path / "EduardoRL"), "git"
    if case == "no_git_command":
        git_bin = None
        monkeypatch.setattr("t074_dppo_probe.resource_watchdog.shutil.which", lambda _name: None)
    elif case == "git_rc_-127":
        monkeypatch.setattr("t074_dppo_probe.resource_watchdog.subprocess.run",
                            lambda cmd, **_kw: subprocess.CompletedProcess(cmd, -127, "", "git: not found"))
    elif case == "git_missing_at_path":
        git_bin = str(tmp_path / "no-such-git")
    elif case == "git_times_out":
        def slow(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])

        monkeypatch.setattr("t074_dppo_probe.resource_watchdog.subprocess.run", slow)
    elif case == "real_git_no_repo":
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    else:
        git_bin = ""
        (repo / ".git" / "refs").mkdir(parents=True)
        (repo / ".git" / "HEAD").write_bytes(b"\xff\xfe" if case == "head_not_text" else b"ref: refs/main\n")
        if case == "empty_ref":
            (repo / ".git" / "refs" / "main").write_text("\n", encoding="utf-8")
    r = check_eduardorl_version_readonly(repo, git_bin=git_bin)
    assert r["ok"] is False and r["status"] == "head_unavailable_core_files_present"
    assert r["observed_commit"] is None and r["auto_switched"] is False
    assert "could not be read" in r["reason"]
    if case == "git_rc_-127":
        assert "rc=-127" in r["reason"]


@pytest.mark.parametrize("source", ["git", "dot_git"])
def test_m2_only_the_exact_frozen_head_passes(tmp_path, monkeypatch, source):
    frozen = "e8c89b7293e65e632149571b16a1c2d4e33c77fe"
    repo = _fake_eduardorl(tmp_path / "EduardoRL")
    (repo / ".git").mkdir()

    def check(head):
        if source == "git":
            monkeypatch.setattr("t074_dppo_probe.resource_watchdog.subprocess.run",
                                lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, head + "\n", ""))
            return check_eduardorl_version_readonly(repo, git_bin="git")
        (repo / ".git" / "HEAD").write_text(head + "\n", encoding="utf-8")
        return check_eduardorl_version_readonly(repo, git_bin="")

    ok = check(frozen)
    assert ok["ok"] is True and ok["status"] == "matched" and ok["reason"] is None
    for other in ("b" * 40, frozen[:-1] + "0"):
        bad = check(other)
        assert bad["ok"] is False and bad["status"] == "commit_mismatch" and "differs" in bad["reason"]


def test_req7_pinned_pow2_and_sync_peak_calculators():
    assert caching_host_allocator_round_bytes(100) == 512
    assert caching_host_allocator_round_bytes(1_271_398_400) == 2 * (1024 ** 3)

    # Embed + lm_head (each [248320, 5120]) -> sharded /4 = 1.184 GiB -> rounds to 2.0 GiB each
    est = estimate_fsdp2_cpu_offload_ram_gib([([248320, 5120], False), ([248320, 5120], False)], fsdp_size=4)
    assert est["param_pow2_gib"] == 16.0
    assert est["pow2_overhead_gib"] > 0

    sync = estimate_weight_sync_peak_gib()
    assert 32.0 <= sync["sync_peak_low_gib"] <= 34.0
    assert 37.0 <= sync["sync_peak_high_gib"] <= 40.0
