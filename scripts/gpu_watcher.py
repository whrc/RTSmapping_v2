"""The watcher: keeps the project's GPU machines running while they have work, and off when
they have none. Runs from cron on rts-ops every 5 minutes, one pass per run, so a reboot of
rts-ops cannot orphan anything.

It acts on three kinds of machine and nothing else:

  rts-train (role=train)  A wave is active while metadata `queue` is set and `wave-done` is
                          not "1". Stopped + active  -> start it (Spot preemption, or a start
                          that found no capacity). Running + done -> stop it (the power-off
                          failed). Running + no new log line for `train_stale_after_s` ->
                          alert. A finished wave is announced once.
  rts-infer-YYYY (MIG)    Every shard done -> resize to 0. No VM running for
                          `no_capacity_alert_after_s` -> alert.
  rts-cpu (role=cpu)      Running for `idle_reminder_after_s` -> a reminder, never a stop.

Safety: it touches only resources labelled owner=rts whose names match the patterns below,
and its only actions are start, stop and resize-to-0. It never creates or deletes. A VM with
metadata `watcher=off` is left alone, for working on it by hand. Anything the rules do not
cover is left to a person or a Claude Code session, starting from `--status`.

Rules and thresholds: computing/gpu_operations.md and configs/gpu_watcher.yaml.

Usage:
    python scripts/gpu_watcher.py             # act, and post alerts to Slack
    python scripts/gpu_watcher.py --dry-run   # print what it would do; change nothing
    python scripts/gpu_watcher.py --status    # one line per machine
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

from interannual_inference import notify  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

CONFIG = REPO / "configs" / "gpu_watcher.yaml"
VM_NAME_RE = re.compile(r"^rts-(train|cpu)(-[a-z0-9-]+)?$")
MIG_NAME_RE = re.compile(r"^rts-infer-[0-9]{4}$")


@dataclass
class Vm:
    """One owner=rts instance, reduced to what the rules read."""

    name: str
    zone: str
    status: str
    role: str
    meta: dict[str, str] = field(default_factory=dict)
    last_start: Optional[float] = None


@dataclass
class Mig:
    """One rts-infer-YYYY managed instance group."""

    name: str
    location: str           # the zone of a zonal MIG, the region of a regional one
    regional: bool
    target_size: int
    running: int
    run_base: Optional[str]


@dataclass
class Action:
    """One thing the watcher will do: start | stop | resize0 | alert."""

    kind: str
    target: str
    reason: str
    key: str = ""           # announce-once key, for alerts


# --------------------------------------------------------------------------
# Pure rules (unit tested)
# --------------------------------------------------------------------------
def parse_time(ts: Optional[str]) -> Optional[float]:
    """A GCE RFC 3339 timestamp as epoch seconds; None when absent."""
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def metadata_dict(instance: dict) -> dict[str, str]:
    """Instance metadata items as a plain dict."""
    items = (instance.get("metadata") or {}).get("items") or []
    return {i["key"]: i.get("value", "") for i in items}


def wave_active(meta: dict[str, str]) -> bool:
    """A training wave is active while it has a queue and is not marked done."""
    return bool(meta.get("queue", "").strip()) and meta.get("wave-done") != "1"


def waits_to_start(vm: Vm) -> bool:
    """A role=train VM that has an active wave and is not running.

    Every state but RUNNING counts, not only TERMINATED. While a start is under way the VM is
    PROVISIONING or STAGING for some seconds, and a pass that lands there must not begin the
    no-capacity count again (2026-12-28: the alert came 1.3 h late).
    """
    return (vm.status != "RUNNING" and wave_active(vm.meta)
            and vm.meta.get("watcher") != "off")


def heartbeat_age(hb: Optional[dict], now: float) -> Optional[float]:
    """Seconds since the wave last showed life; None when there is no heartbeat.

    Takes the older of two signals: when the heartbeat was written (the loop is alive) and
    when the newest log line was written (training is moving). Either one going stale means
    something has stopped.
    """
    if not hb:
        return None
    return now - min(float(hb.get("at", 0)), float(hb.get("log_mtime", 0)))


def select_vms(instances: list[dict]) -> list[Vm]:
    """Keep only our training and CPU VMs: owner=rts, a role we act on, a matching name."""
    out = []
    for inst in instances:
        labels = inst.get("labels") or {}
        name, role = inst.get("name", ""), labels.get("role", "")
        if labels.get("owner") != "rts" or role not in ("train", "cpu"):
            continue
        if not VM_NAME_RE.match(name) or not name.startswith(f"rts-{role}"):
            continue
        out.append(Vm(name=name, zone=inst["zone"].rsplit("/", 1)[-1], status=inst["status"],
                      role=role, meta=metadata_dict(inst),
                      last_start=parse_time(inst.get("lastStartTimestamp"))))
    return out


def select_migs(groups: list[dict]) -> list[dict]:
    """Keep only per-year inference fleets (rts-infer-YYYY)."""
    return [g for g in groups if MIG_NAME_RE.match(g.get("name", ""))]


def update_since(seen: dict, key: str, condition: bool, now: float) -> None:
    """Remember when `condition` first held; forget it once it stops holding."""
    if condition:
        seen.setdefault(key, now)
    else:
        seen.pop(key, None)


def idle_actions(vm: Vm, now: float, cfg: dict) -> list[Action]:
    """A reminder for a VM that has been up a long time with no job. Never a stop."""
    if vm.meta.get("watcher") == "off" or vm.status != "RUNNING" or vm.last_start is None:
        return []
    up = now - vm.last_start
    if up < cfg["idle_reminder_after_s"]:
        return []
    return [Action("alert", vm.name,
                   f":money_with_wings: *{vm.name}* has been running {up / 3600:.0f} h. "
                   "Stop it if its job is done.",
                   key=f"idle:{vm.name}:{vm.last_start}")]


def train_actions(vm: Vm, hb: Optional[dict], now: float, cfg: dict,
                  seen: dict) -> list[Action]:
    """The rules for a role=train VM."""
    meta = vm.meta
    if meta.get("watcher") == "off":
        return []
    wave = meta.get("wave-id", "?")

    if vm.status == "TERMINATED":
        if wave_active(meta):
            acts = [Action("start", vm.name, f"wave {wave} is not done")]
            since = seen.get(f"since:start:{vm.name}")
            if since is not None and now - since > cfg["no_capacity_alert_after_s"]:
                acts.append(Action(
                    "alert", vm.name,
                    f":hourglass: *{vm.name}* has not started for {(now - since) / 3600:.1f} h "
                    f"(wave {wave}) — no Spot capacity? Wait, change shape or zone, or go "
                    "on-demand.",
                    key=f"train:{vm.name}:nocap:{since}"))
            return acts
        if meta.get("wave-done") == "1" and hb and hb.get("wave_done") \
                and hb.get("wave_id") == wave:
            err = f", error: {hb['error']}" if hb.get("error") else ""
            return [Action("alert", vm.name,
                           f":white_check_mark: *{vm.name}* finished wave {wave} "
                           f"(pool rc={hb.get('pool_rc')}{err}). Next: harvest the runs "
                           "into the ledger.",
                           key=f"train:{vm.name}:done:{wave}")]
        return []

    if vm.status != "RUNNING":
        return []           # starting or stopping; look again next pass

    if not wave_active(meta):
        if meta.get("wave-done") == "1" and meta.get("queue", "").strip():
            return [Action("stop", vm.name, f"wave {wave} is done but the VM is still up")]
        return idle_actions(vm, now, cfg)   # started by hand, no wave

    if vm.last_start is not None and now - vm.last_start > cfg["train_stale_after_s"]:
        age = heartbeat_age(hb, now)
        if age is None or age > cfg["train_stale_after_s"]:
            what = "no heartbeat" if age is None else f"no new log line for {age / 60:.0f} min"
            return [Action("alert", vm.name,
                           f":warning: *{vm.name}* looks stuck (wave {wave}): {what}.\n"
                           f"last line: `{(hb or {}).get('line', '')}`",
                           key=f"train:{vm.name}:stuck:{vm.last_start}")]
    return []


def fleet_actions(mig: Mig, snap: Optional[dict], now: float, cfg: dict,
                  seen: dict) -> list[Action]:
    """The rules for an rts-infer-YYYY fleet."""
    if mig.target_size == 0:
        return []
    if snap is not None:
        total, done = snap["shards"]["total"], snap["shards"]["done"]
        if total > 0 and done >= total:
            return [Action("resize0", mig.name, f"all {total} shards done"),
                    Action("alert", mig.name,
                           f":white_check_mark: *{mig.name}*: all {total} shards done — fleet "
                           "resized to 0. Next: reconcile, then merge and vectorize on rts-cpu.",
                           key=f"infer:{mig.name}:done:{total}")]
    if mig.running == 0:
        since = seen.get(f"since:norun:{mig.name}")
        if since is not None and now - since > cfg["no_capacity_alert_after_s"]:
            return [Action("alert", mig.name,
                           f":hourglass: *{mig.name}* wants {mig.target_size} VMs but none has "
                           f"run for {(now - since) / 3600:.1f} h — no Spot capacity? Wait, add "
                           "zones, or recreate the template with SPOT=0.",
                           key=f"infer:{mig.name}:nocap:{since}")]
    return []


def unannounced(actions: list[Action], seen: dict) -> list[Action]:
    """Drop alerts already announced; keep every other action."""
    return [a for a in actions if a.kind != "alert" or a.key not in seen]


# --------------------------------------------------------------------------
# Reading the project (gcloud + GCS)
# --------------------------------------------------------------------------
def _gcloud() -> str:
    exe = shutil.which("gcloud")
    if exe is None:
        raise RuntimeError("gcloud is not on PATH")
    return exe


def gcloud_json(args: list[str]):
    """Run a read-only gcloud command and parse its JSON output."""
    out = subprocess.run([_gcloud(), *args, "--format=json"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout or "null") or []


def list_vms(project: str) -> list[Vm]:
    """Our training and CPU VMs."""
    return select_vms(gcloud_json(["compute", "instances", "list", f"--project={project}",
                                   "--filter=labels.owner=rts"]))


def list_migs(project: str) -> list[Mig]:
    """Our per-year fleets, with running counts and the run base from their template."""
    migs = []
    for g in select_migs(gcloud_json(["compute", "instance-groups", "managed", "list",
                                      f"--project={project}", "--filter=name~^rts-infer-"])):
        regional = bool(g.get("region"))
        loc = (g.get("region") or g.get("zone") or "").rsplit("/", 1)[-1]
        where = f"--region={loc}" if regional else f"--zone={loc}"
        insts = gcloud_json(["compute", "instance-groups", "managed", "list-instances",
                             g["name"], f"--project={project}", where])
        running = sum(1 for i in insts if i.get("instanceStatus") == "RUNNING")
        run_base = None
        tmpl = (g.get("instanceTemplate") or "").rsplit("/", 1)[-1]
        if tmpl:
            t = gcloud_json(["compute", "instance-templates", "describe", tmpl,
                             f"--project={project}"])
            items = ((t.get("properties") or {}).get("metadata") or {}).get("items") or []
            run_base = next((i.get("value") for i in items if i["key"] == "run-base"), None)
        migs.append(Mig(name=g["name"], location=loc, regional=regional,
                        target_size=int(g.get("targetSize", 0)), running=running,
                        run_base=run_base))
    return migs


def read_heartbeat(prefix: str, name: str, project: str) -> Optional[dict]:
    """The training heartbeat JSON, or None when absent or unreadable."""
    from google.cloud import storage
    bucket, _, key = f"{prefix.rstrip('/')}/{name}.json"[len("gs://"):].partition("/")
    try:
        return json.loads(storage.Client(project=project).bucket(bucket).blob(key)
                          .download_as_text())
    except Exception:  # noqa: BLE001 - a missing or half-written heartbeat reads as none
        return None


def fleet_snapshot(run_base: Optional[str]) -> Optional[dict]:
    """Queue progress for a fleet's run base; None when it cannot be read yet."""
    if not run_base:
        return None
    from scripts.inference_progress import inference_snapshot
    try:
        return inference_snapshot(run_base)
    except Exception as exc:  # noqa: BLE001 - no index yet, or a transient read error
        logger.info("no progress for %s yet: %s", run_base, exc)
        return None


# --------------------------------------------------------------------------
# Acting
# --------------------------------------------------------------------------
def execute(a: Action, vms: dict[str, Vm], migs: dict[str, Mig], project: str,
            url: Optional[str], dry_run: bool, seen: dict) -> None:
    """Carry out one action. A failed start or resize is retried on the next pass."""
    if dry_run:
        print(f"{a.kind.upper():8s} {a.target}: {a.reason}")
        return
    if a.kind == "alert":
        if url is None:
            logger.error("no Slack webhook — unannounced: %s", a.reason)
        elif notify.post(url, a.reason):
            seen[a.key] = time.time()
        return
    if a.kind in ("start", "stop"):
        vm = vms[a.target]
        args = ["compute", "instances", a.kind, vm.name, f"--zone={vm.zone}",
                f"--project={project}", "--quiet"]
    elif a.kind == "resize0":
        mig = migs[a.target]
        where = f"--region={mig.location}" if mig.regional else f"--zone={mig.location}"
        args = ["compute", "instance-groups", "managed", "resize", mig.name, "--size=0",
                where, f"--project={project}"]
    else:
        raise ValueError(f"unknown action {a.kind!r}")
    r = subprocess.run([_gcloud(), *args], capture_output=True, text=True)
    if r.returncode == 0:
        logger.warning("%s %s: %s", a.kind, a.target, a.reason)
    else:
        logger.warning("%s %s failed, next pass retries: %s",
                       a.kind, a.target, r.stderr.strip()[-300:])


def status_lines(vms: list[Vm], hbs: dict[str, Optional[dict]], migs: list[Mig],
                 snaps: dict[str, Optional[dict]], plan: list[Action], now: float) -> list[str]:
    """One line per machine: what it is doing and what the watcher would do about it."""
    todo: dict[str, list[str]] = {}
    for a in plan:
        todo.setdefault(a.target, []).append(a.kind)
    lines = []
    for vm in vms:
        up = f"up {(now - vm.last_start) / 3600:.1f} h" \
            if vm.status == "RUNNING" and vm.last_start else ""
        job = ""
        if vm.role == "train":
            hb = hbs.get(vm.name)
            age = heartbeat_age(hb, now)
            job = (f"wave {vm.meta.get('wave-id', '-')} "
                   f"{'active' if wave_active(vm.meta) else 'idle'}"
                   + (f", log {age / 60:.0f} min old" if age is not None and
                      wave_active(vm.meta) else "")
                   + (", watcher=off" if vm.meta.get("watcher") == "off" else ""))
        lines.append(f"{vm.name:18s} {vm.role:6s} {vm.status:11s} {vm.zone:11s} "
                     f"{up:11s} {job:40s} -> {', '.join(todo.get(vm.name, [])) or 'nothing'}")
    for mig in migs:
        s = snaps.get(mig.name)
        prog = f"{s['shards']['done']}/{s['shards']['total']} shards" if s else "no progress"
        lines.append(f"{mig.name:18s} fleet  size {mig.target_size:<3d} running {mig.running:<3d} "
                     f"{mig.location:11s} {prog:40s} -> "
                     f"{', '.join(todo.get(mig.name, [])) or 'nothing'}")
    return lines or ["no owner=rts GPU or CPU machines"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--dry-run", action="store_true",
                   help="print what would be done; change nothing and post nothing")
    p.add_argument("--status", action="store_true", help="print one line per machine")
    args = p.parse_args()
    setup_logging(level="WARNING")

    cfg = yaml.safe_load(args.config.read_text())
    project = cfg["project"]
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project)
    now = time.time()
    state_path = Path(cfg["state_file"])
    seen = json.loads(state_path.read_text()) if state_path.is_file() else {}

    vms, migs = list_vms(project), list_migs(project)
    hbs: dict[str, Optional[dict]] = {}
    snaps: dict[str, Optional[dict]] = {}
    plan: list[Action] = []

    for vm in vms:
        if vm.role == "train":
            update_since(seen, f"since:start:{vm.name}", waits_to_start(vm), now)
            hbs[vm.name] = read_heartbeat(cfg["heartbeat_prefix"], vm.name, project)
            plan += train_actions(vm, hbs[vm.name], now, cfg, seen)
        else:
            plan += idle_actions(vm, now, cfg)
    for mig in migs:
        update_since(seen, f"since:norun:{mig.name}",
                     mig.target_size > 0 and mig.running == 0, now)
        snaps[mig.name] = fleet_snapshot(mig.run_base) if mig.target_size > 0 else None
        plan += fleet_actions(mig, snaps[mig.name], now, cfg, seen)
    plan = unannounced(plan, seen)

    if args.status:
        print("\n".join(status_lines(vms, hbs, migs, snaps, plan, now)))
        return 0

    url = notify.webhook_url({"alerts": {"webhook_file": cfg["webhook_file"]}})
    by_vm, by_mig = {v.name: v for v in vms}, {m.name: m for m in migs}
    for a in plan:
        execute(a, by_vm, by_mig, project, url, args.dry_run, seen)
    if not args.dry_run:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(seen, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
