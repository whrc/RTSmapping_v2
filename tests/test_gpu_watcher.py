"""Tests for scripts/gpu_watcher.py — the rules that start, stop and resize paid machines.

The watcher's mistakes cost money in both directions: a missed restart leaves a training
wave idle for hours, and a wrong start or a missed stop bills a GPU nobody is using. So
these tests pin each rule to the exact states that should and should not trigger it, and
pin the safety filter that keeps the watcher away from anything that is not ours.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import gpu_watcher as W  # noqa: E402

CFG = {"train_stale_after_s": 3600, "no_capacity_alert_after_s": 10800,
       "idle_reminder_after_s": 43200}
NOW = 1_800_000_000.0


def _vm(status: str = "TERMINATED", role: str = "train", last_start: float | None = NOW - 7200,
        **meta: str) -> W.Vm:
    """A VM whose metadata keys are written with underscores (wave_done -> wave-done)."""
    return W.Vm(name=f"rts-{role}", zone="us-west1-b", status=status, role=role,
                meta={k.replace("_", "-"): v for k, v in meta.items()}, last_start=last_start)


def _active(**kw) -> W.Vm:
    return _vm(queue="cfg_a cfg_b", wave_done="0", wave_id="w1", **kw)


def _kinds(actions: list[W.Action]) -> list[str]:
    return [a.kind for a in actions]


def _hb(age_s: float, log_age_s: float | None = None, **extra) -> dict:
    log_age_s = age_s if log_age_s is None else log_age_s
    return {"at": NOW - age_s, "log_mtime": NOW - log_age_s, "line": "epoch=12", **extra}


# --------------------------------------------------------------------------
# training: start / stop
# --------------------------------------------------------------------------
def test_starts_a_stopped_vm_whose_wave_is_not_done():
    """Spot preemption leaves the VM TERMINATED mid-wave; the watcher must bring it back."""
    assert _kinds(W.train_actions(_active(), None, NOW, CFG, {})) == ["start"]


def test_leaves_a_stopped_vm_alone_when_its_wave_is_done_or_absent():
    done = _vm(queue="cfg_a", wave_done="1", wave_id="w1")
    assert W.train_actions(done, None, NOW, CFG, {}) == []
    assert W.train_actions(_vm(), None, NOW, CFG, {}) == [], "no queue means no wave"


def test_watcher_off_leaves_even_an_active_wave_alone():
    vm = _active(watcher="off")
    assert W.train_actions(vm, None, NOW, CFG, {}) == []


def test_stops_a_running_vm_whose_wave_is_done():
    """The startup script's power-off failed: the GPU is billing with nothing to do."""
    vm = _vm(status="RUNNING", queue="cfg_a", wave_done="1", wave_id="w1")
    assert _kinds(W.train_actions(vm, None, NOW, CFG, {})) == ["stop"]


def test_never_stops_a_running_vm_that_has_no_wave():
    """Started by hand (no queue ever set): a reminder after a long time, never a stop."""
    early = _vm(status="RUNNING", last_start=NOW - 3600)
    assert W.train_actions(early, None, NOW, CFG, {}) == []
    late = _vm(status="RUNNING", last_start=NOW - 50000)
    assert _kinds(W.train_actions(late, None, NOW, CFG, {})) == ["alert"]


def test_transitional_states_are_left_for_the_next_pass():
    for status in ("STAGING", "PROVISIONING", "STOPPING", "SUSPENDING"):
        assert W.train_actions(_active(status=status), None, NOW, CFG, {}) == []


# --------------------------------------------------------------------------
# training: liveness
# --------------------------------------------------------------------------
def test_a_stale_log_on_a_running_wave_alerts_with_a_per_boot_key():
    vm = _active(status="RUNNING")
    acts = W.train_actions(vm, _hb(age_s=60, log_age_s=7200), NOW, CFG, {})
    assert _kinds(acts) == ["alert"]
    assert acts[0].key == f"train:rts-train:stuck:{vm.last_start}"


def test_no_stuck_alert_in_the_first_hour_after_a_boot():
    """At boot the heartbeat is the previous wave's; give the new one time to write."""
    vm = _active(status="RUNNING", last_start=NOW - 600)
    assert W.train_actions(vm, None, NOW, CFG, {}) == []


def test_a_fresh_heartbeat_is_not_stuck():
    vm = _active(status="RUNNING")
    assert W.train_actions(vm, _hb(age_s=300, log_age_s=500), NOW, CFG, {}) == []


def test_a_missing_heartbeat_after_the_grace_period_is_stuck():
    vm = _active(status="RUNNING")
    assert _kinds(W.train_actions(vm, None, NOW, CFG, {})) == ["alert"]


def test_heartbeat_age_takes_the_older_signal():
    assert W.heartbeat_age(_hb(age_s=60, log_age_s=4000), NOW) == 4000
    assert W.heartbeat_age(_hb(age_s=4000, log_age_s=60), NOW) == 4000
    assert W.heartbeat_age(None, NOW) is None


def test_a_finished_wave_is_announced():
    vm = _vm(queue="cfg_a", wave_done="1", wave_id="w1")
    acts = W.train_actions(vm, _hb(10, wave_done=True, wave_id="w1", pool_rc=0), NOW, CFG, {})
    assert _kinds(acts) == ["alert"] and acts[0].key == "train:rts-train:done:w1"


def test_a_previous_waves_heartbeat_does_not_announce_the_current_one():
    vm = _vm(queue="cfg_a", wave_done="1", wave_id="w2")
    assert W.train_actions(vm, _hb(10, wave_done=True, wave_id="w1"), NOW, CFG, {}) == []


def test_no_capacity_alert_only_after_the_threshold():
    vm = _active()
    recent = {"since:start:rts-train": NOW - 600}
    assert _kinds(W.train_actions(vm, None, NOW, CFG, recent)) == ["start"]
    old = {"since:start:rts-train": NOW - 20000}
    assert _kinds(W.train_actions(vm, None, NOW, CFG, old)) == ["start", "alert"]


def test_the_no_capacity_count_runs_through_a_start_that_is_under_way():
    """A pass can land in the middle of a start (2026-12-28); the count must not begin again."""
    for status in ("TERMINATED", "PROVISIONING", "STAGING", "STOPPING"):
        assert W.waits_to_start(_active(status=status)), status
    assert not W.waits_to_start(_active(status="RUNNING")), "running: the wait is over"
    assert not W.waits_to_start(_vm(queue="cfg_a", wave_done="1", wave_id="w1")), "wave done"
    assert not W.waits_to_start(_active(watcher="off")), "hand work on the VM"


# --------------------------------------------------------------------------
# inference fleets
# --------------------------------------------------------------------------
def _mig(target: int = 4, running: int = 4) -> W.Mig:
    return W.Mig(name="rts-infer-2019", location="us-west1", regional=True,
                 target_size=target, running=running, run_base="gs://b/inference/2019q3_south")


def _snap(done: int, total: int) -> dict:
    return {"shards": {"done": done, "total": total}}


def test_resizes_a_fleet_once_every_shard_is_done():
    acts = W.fleet_actions(_mig(), _snap(2079, 2079), NOW, CFG, {})
    assert _kinds(acts) == ["resize0", "alert"]


def test_does_not_resize_a_fleet_with_shards_left():
    assert W.fleet_actions(_mig(), _snap(2078, 2079), NOW, CFG, {}) == []


def test_an_unreadable_or_empty_queue_never_resizes():
    """No index yet (total 0) or no snapshot must not read as 'everything done'."""
    assert W.fleet_actions(_mig(), _snap(0, 0), NOW, CFG, {}) == []
    assert W.fleet_actions(_mig(), None, NOW, CFG, {}) == []


def test_a_fleet_already_at_zero_is_left_alone():
    assert W.fleet_actions(_mig(target=0, running=0), _snap(10, 10), NOW, CFG, {}) == []


def test_an_empty_fleet_alerts_after_the_threshold():
    mig = _mig(running=0)
    assert W.fleet_actions(mig, _snap(5, 2079), NOW, CFG, {"since:norun:rts-infer-2019": NOW - 600}) == []
    acts = W.fleet_actions(mig, _snap(5, 2079), NOW, CFG,
                           {"since:norun:rts-infer-2019": NOW - 20000})
    assert _kinds(acts) == ["alert"]


# --------------------------------------------------------------------------
# safety and bookkeeping
# --------------------------------------------------------------------------
def _inst(name: str, **labels: str) -> dict:
    return {"name": name, "zone": "https://x/zones/us-west1-b", "status": "RUNNING",
            "labels": labels, "metadata": {"items": [{"key": "queue", "value": "a"}]},
            "lastStartTimestamp": "2026-11-19T08:00:00.000-08:00"}


def test_select_vms_keeps_only_our_training_and_cpu_vms():
    kept = W.select_vms([
        _inst("rts-train", owner="rts", role="train"),
        _inst("rts-cpu", owner="rts", role="cpu"),
        _inst("rts-ops", owner="rts", role="ops"),        # never acted on
        _inst("rts-train", role="train"),                 # not labelled ours
        _inst("download-vm", owner="rts", role="train"),  # not our name
        _inst("rts-cpu", owner="rts", role="train"),      # name and role disagree
    ])
    assert [(v.name, v.role) for v in kept] == [("rts-train", "train"), ("rts-cpu", "cpu")]
    assert kept[0].meta == {"queue": "a"} and kept[0].zone == "us-west1-b"


def test_select_migs_keeps_only_year_fleets():
    names = ["rts-infer-2019", "rts-infer-pilot", "rts-infer-20190", "gke-water-pool"]
    assert [g["name"] for g in W.select_migs([{"name": n} for n in names])] == ["rts-infer-2019"]


def test_update_since_sets_once_and_clears():
    seen: dict = {}
    W.update_since(seen, "k", True, 100.0)
    W.update_since(seen, "k", True, 200.0)
    assert seen["k"] == 100.0, "the first sighting is kept"
    W.update_since(seen, "k", False, 300.0)
    assert "k" not in seen


def test_unannounced_drops_seen_alerts_but_keeps_actions():
    acts = [W.Action("start", "rts-train", "r"), W.Action("alert", "rts-train", "m", key="k1"),
            W.Action("alert", "rts-train", "m", key="k2")]
    assert [a.key or a.kind for a in W.unannounced(acts, {"k1": 1.0})] == ["start", "k2"]


def test_parse_time_handles_gce_offsets():
    assert W.parse_time("2026-11-19T16:00:00.000-00:00") == W.parse_time("2026-11-19T08:00:00.000-08:00")
    assert W.parse_time("2026-11-19T16:00:00Z") == W.parse_time("2026-11-19T16:00:00.000+00:00")
    assert W.parse_time(None) is None
