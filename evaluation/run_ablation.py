"""20-episode real-robot ablation runner. Models live in models.json next to this file.

    uv run python local/ablation_eval/run_ablation.py --list
    uv run python local/ablation_eval/run_ablation.py --run 03 --dry_run
    uv run python local/ablation_eval/run_ablation.py --run 03            # records the remaining episodes
    uv run python local/ablation_eval/run_ablation.py --run 10c --print-server

Local models (ACT / SmolVLA / Diffusion) run `lerobot-rollout --strategy.type=episodic` on MPS. Remote pi05 models
record through local/robot_client_record.py against a policy_server_rtc on `ssh lab`; when the server port is not
reachable the exact server + tunnel commands are printed instead (nothing is ever started on lab from here).

Every run writes a new dataset ~/.cache/huggingface/lerobot/local/rollout_ablation20_<id>_<YYYYmmdd_HHMMSS> (lerobot-rollout
requires the "rollout_" prefix; the timestamp is ours, so local runs pass --dataset.no_stamp=true); episodes are
counted across all of them, so an interrupted run resumes with only the missing episodes (--fresh to ignore).
Keep one serving setup per model id: recording `--alt-server` episodes into the same id mixes two conditions.
"""

import argparse
import dataclasses
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

from registry import (
    REPO, RUNS_LOG, count_episodes, dataset_dirs, find_model, load_registry, repo_id_for,
    resolve_local_checkpoint, split_dataset_dirs,
)

PORT_DEFAULT = os.environ.get("SO101_PORT", "/dev/tty.usbmodem_SO101")

# lerobot-rollout's episodic run() saves the in-progress episode on Esc and on Ctrl+C (shutdown event, then its
# finally block); robot_client_record saves it on Esc. A saved episode counts toward the target however short it is.
KEYS_NOTE = """
  keys:  → end the episode now and SAVE it (counts)    ← discard it, re-record after the reset
         Esc mid-episode SAVES the partial episode (local models: Ctrl+C too), and it counts toward the target
         to abort without counting it: press ← first, then Esc during the reset phase
"""


def width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def pad(s: str, n: int) -> str:
    return s + " " * max(n - width(s), 0)


def remote_status(models: list[dict]) -> dict[str, str]:
    """One read-only `ls -d` on lab for every remote checkpoint."""
    paths = [m["checkpoint"] for m in models if m["mode"] == "remote"]
    try:
        out = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", "lab",
             "ls -d " + " ".join(shlex.quote(p) for p in paths) + " 2>/dev/null; true"],
            capture_output=True, text=True, timeout=20,
        ).stdout.split()
    except (subprocess.TimeoutExpired, OSError):
        return {p: "? (ssh failed)" for p in paths}
    return {p: ("OK" if p in out else "MISSING") for p in paths}


def episode_breakdown(model_id: str) -> tuple[int, int]:
    """Return (legacy_episodes, new_episodes) for `model_id`."""
    leg, new = split_dataset_dirs(model_id)
    return sum(count_episodes(d) for d in leg), sum(count_episodes(d) for d in new)


def done_episodes(model_id: str) -> int:
    return sum(count_episodes(d) for d in dataset_dirs(model_id))


def cmd_list(common: dict, models: list[dict], no_ssh: bool) -> None:
    remote = {} if no_ssh else remote_status(models)
    target = int(common["num_episodes"])
    rows = []
    for m in models:
        if m["mode"] == "local":
            _, status = resolve_local_checkpoint(m)
        else:
            status = remote.get(m["checkpoint"], "unchecked (--no-ssh)")
        leg_n, new_n = episode_breakdown(m["id"])
        tot = leg_n + new_n
        need = max(0, target - tot)
        tag = f"{m['id']}*" if m.get("optional") else m["id"]
        rows.append((tag, m["label"], m["mode"].upper(), status, f"{tot} / {target} ({leg_n}+{new_n})", str(need)))
    head = ("ID", "Label", "Mode", "Checkpoint", "Episodes (Leg+New)", "Need")
    ws = [max(width(r[i]) for r in [head, *rows]) for i in range(len(head))]
    line = lambda r: "  ".join(pad(c, w) for c, w in zip(r, ws))  # noqa: E731
    print(line(head))
    print("  ".join("-" * w for w in ws))
    for r in rows:
        print(line(r))
    print("\n(* optional extra model; core PPT ablation rows have no *)")


def server_reachable(address: str, timeout: float = 4.0) -> bool:
    """TCP connect, then a gRPC handshake: an `ssh -L` tunnel accepts TCP locally even with no server on lab."""
    host, port = address.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=2.0):
            pass
    except OSError:
        return False
    import grpc

    channel = grpc.insecure_channel(address)
    try:
        grpc.channel_ready_future(channel).result(timeout=timeout)
        return True
    except grpc.FutureTimeoutError:
        return False
    finally:
        channel.close()


def flag_names(args: list[str]) -> list[str]:
    return [a.split("=", 1)[0] for a in args if a.startswith("--")]


_ROLLOUT_HELP: str | None = None


def rollout_flags() -> set[str]:
    """Every --flag lerobot-rollout accepts for an so101_follower (robot subfields only show with a robot type)."""
    global _ROLLOUT_HELP
    if _ROLLOUT_HELP is None:
        _ROLLOUT_HELP = subprocess.run(
            ["uv", "run", "lerobot-rollout", "--robot.type=so101_follower", "--help"],
            cwd=REPO, capture_output=True, text=True,
        ).stdout
    return set(re.findall(r"(--[A-Za-z_][\w.]*)", _ROLLOUT_HELP))


def dataclass_flags(cls, prefix: str = "") -> set[str]:
    return {f"--{prefix}{f.name}" for f in dataclasses.fields(cls)}


def check_flags(names: list[str], known: set[str], what: str) -> bool:
    bad = [n for n in names if n not in known]
    print(f"  [flag check] {what}: {len(names) - len(bad)}/{len(names)} known" + (f"; UNKNOWN: {bad}" if bad else ""))
    return not bad


def local_cmd(common: dict, m: dict, ckpt: Path, args, n: int, ts: str) -> list[str]:
    return [
        "uv", "run", "lerobot-rollout",
        *common["local_args"],
        f"--policy.path={ckpt.relative_to(REPO) if ckpt.is_relative_to(REPO) else ckpt}",
        f"--robot.port={args.port}",
        *common["robot_args"],
        f"--dataset.repo_id={repo_id_for(m['id'], ts)}",
        "--dataset.no_stamp=true",  # the repo_id already carries the timestamp; lerobot-rollout would append another
        f"--dataset.num_episodes={n}",
        f"--dataset.episode_time_s={args.episode_time_s}",
        f"--dataset.reset_time_s={args.reset_time_s}",
        f"--dataset.single_task={common['task']}",
        *m.get("extra_args", []),
    ]


def remote_client_cmd(common: dict, m: dict, args, n: int) -> list[str]:
    return [
        "uv", "run", "python", "local/robot_client_record.py",
        f"--repo_id={repo_id_for(m['id'], None)}",  # the client appends _<YYYYmmdd_HHMMSS>
        f"--num_episodes={n}",
        f"--episode_time_s={args.episode_time_s}",
        f"--reset_time_s={args.reset_time_s}",
        f"--server_address={args.server_address}",
        f"--robot.port={args.port}",
        *common["robot_args"],
        f"--task={common['task']}",
        f"--pretrained_name_or_path={m['checkpoint']}",
        *common["client_args"],
    ]


def server_cmd(common: dict, m: dict, port: str, alt: bool) -> list[str]:
    rtc = m["alt_server_args"] if alt else m["server_args"]
    return ["-m", "lerobot.async_inference.policy_server_rtc", *common["server_base_args"], f"--port={port}", *rtc]


def lab_server_mismatch(common: dict, m: dict, port: str, alt: bool) -> str | None:
    """None when the policy server listening on lab:<port> was started with exactly this model's server args.

    The server loads whatever checkpoint the client sends but fixes its RTC settings at launch, so a server left
    running from another model (guided vs trained, horizon, --rtc=false) would serve this one under the wrong
    condition without any error. Read-only `pgrep` on lab."""
    want = sorted(flag for flag in server_cmd(common, m, port, alt) if flag.startswith("--"))
    try:
        out = subprocess.run(["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", "lab", "pgrep -af '[p]olicy_server'"],
                             capture_output=True, text=True, timeout=20).stdout
    except (subprocess.TimeoutExpired, OSError) as e:
        return f"could not read the server command line on lab ({e})"
    procs = [ln for ln in out.splitlines() if f"--port={port}" in ln.split()]
    if not procs:
        return f"no policy server process with --port={port} on lab (is the tunnel pointing elsewhere?)"
    for ln in procs:
        got = sorted(t for t in ln.split() if t.startswith("--"))
        if "lerobot.async_inference.policy_server_rtc" not in ln.split() or got != want:
            return f"running: {ln.strip()}\n  expected flags: {' '.join(want)}"
    return None


def print_server(common: dict, m: dict, args) -> None:
    port = args.server_address.rsplit(":", 1)[1]
    srv = " ".join(shlex.quote(a) for a in server_cmd(common, m, port, args.alt_server))
    log = f"~/ablation_pi05_{port}.log"
    print(f"\n# 1) start the policy server on lab (only ONE pi05 at a time: lab earlyoom kills a second load)")
    print(f"ssh lab 'cd {common['lab_repo']} && tmux new -d -s ablation_pi05 \".venv/bin/python {srv} 2>&1 | tee {log}\"'")
    print(f"# 2) tunnel the port to this Mac (leave it open)")
    print(f"ssh -N -L {port}:127.0.0.1:{port} lab")
    print(f"# 3) re-run: uv run python local/ablation_eval/run_ablation.py --run {m['id']}")
    print(f"# stop later: ssh lab 'tmux kill-session -t ablation_pi05'")
    if "alt_server_args" in m and not args.alt_server:
        print(f"# alternative serving (separate condition, do not mix into the same id): {' '.join(m['alt_server_args'])}")
    if m.get("note"):
        print(f"# note: {m['note']}")


def log_run(record: dict) -> None:
    with RUNS_LOG.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cmd_run(common: dict, m: dict, args) -> int:
    done = 0 if args.fresh else done_episodes(m["id"])
    n = args.num_episodes - done
    print(f"\n=== {m['id']} · {m['label']} · {m['mode'].upper()} · done {done}/{args.num_episodes}")
    if m.get("note"):
        print(f"  note: {m['note']}")
    if n <= 0:
        print("  all episodes recorded (use --fresh or a larger --num_episodes to record more)")
        if not args.dry_run:
            return 0
        n = args.num_episodes
        print(f"  dry run: showing the command for {n} episodes anyway")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if m["mode"] == "local":
        ckpt, status = resolve_local_checkpoint(m)
        print(f"  checkpoint: {ckpt.relative_to(REPO) if ckpt else m['checkpoint_auto']}  [{status}]")
        if ckpt is None or status == "MISSING":
            print(f"  {status}: no usable checkpoint yet, nothing to run")
            return 0
        cfg = json.loads((ckpt / "config.json").read_text())
        keys = ("chunk_size", "n_action_steps", "n_obs_steps", "noise_scheduler_type", "num_inference_steps")
        print("  native policy config: " + ", ".join(f"{k}={cfg[k]}" for k in keys if k in cfg))
        cmd = local_cmd(common, m, ckpt, args, n, ts)
        print("  HF_HUB_OFFLINE=1 " + shlex.join(cmd))
        if args.dry_run:
            # --policy.path is special-cased by the parser (it loads the checkpoint config), and the other --policy.*
            # flags override fields of that checkpoint config, so neither shows in the robot-scoped --help
            from lerobot.policies import get_policy_class

            names = flag_names(cmd)
            ok = check_flags([f for f in names if not f.startswith("--policy.")], rollout_flags(), "lerobot-rollout --help")
            policy_cls = get_policy_class(cfg["type"]).config_class
            ok &= check_flags([f for f in names if f.startswith("--policy.") and f != "--policy.path"],
                              dataclass_flags(policy_cls, "policy."), f"{policy_cls.__name__} (checkpoint config)")
            return 0 if ok else 1
    else:
        from lerobot.async_inference.configs import RobotClientConfig
        from lerobot.async_inference.policy_server_rtc import RTCPolicyServerConfig
        from lerobot.robots import RobotConfig
        import lerobot.robots.so_follower  # noqa: F401  (registers so101_follower)

        cmd = remote_client_cmd(common, m, args, n)
        reachable = server_reachable(args.server_address)
        print(f"  checkpoint (lab): {m['checkpoint']}")
        print(f"  server {args.server_address}: {'reachable' if reachable else 'NOT reachable'}")
        if args.dry_run or args.print_server or not reachable:
            print_server(common, m, args)
        print("\n# client (records on this Mac):\n" + shlex.join(cmd))
        if args.dry_run:
            robot_cls = RobotConfig.get_choice_class("so101_follower")
            known = dataclass_flags(RobotClientConfig) | dataclass_flags(robot_cls, "robot.") | {"--robot.type"}
            known |= {"--repo_id", "--num_episodes", "--episode_time_s", "--reset_time_s"}  # robot_client_record's own
            ok = check_flags(flag_names(cmd), known, "RobotClientConfig + robot_client_record")
            srv = server_cmd(common, m, "0", args.alt_server)
            ok &= check_flags(flag_names(srv), dataclass_flags(RTCPolicyServerConfig), "RTCPolicyServerConfig")
            return 0 if ok else 1
        if args.print_server or not reachable:
            return 0
        if bad := lab_server_mismatch(common, m, args.server_address.rsplit(":", 1)[1], args.alt_server):
            print(f"\n  REFUSING: the lab policy server does not match this model's serving setup.\n  {bad}")
            print("  restart it with the command below (tmux kill-session -t ablation_pi05 first):")
            print_server(common, m, args)
            return 1
        print("  lab server flags match this model's serving setup")

    if done and args.fresh:
        print(f"  WARNING --fresh: {done} episodes already in {[d.name for d in dataset_dirs(m['id'])]}; "
              "score_ablation.py merges every dataset of an id, so move those dirs away to keep them out of the score")
    print(KEYS_NOTE)
    # Local policies load from the HF cache only: SmolVLA otherwise queries the Hub for SmolVLM2 on every launch
    # (slower, and it stalls without network on the robot laptop)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"} if m["mode"] == "local" else None
    log_run({"id": m["id"], "launched_at": ts, "episode_time_s": args.episode_time_s, "num_episodes": n,
             "reset_time_s": args.reset_time_s, "cmd": cmd, "hf_hub_offline": env is not None})
    return subprocess.run(cmd, cwd=REPO, env=env).returncode


def cmd_run_missing_local(common: dict, models: list[dict], args) -> int:
    """Interactively backfill all core local models that have fewer than `args.num_episodes` episodes."""
    queue = []
    for m in models:
        if m["mode"] != "local":
            continue
        if m.get("optional") and not args.include_optional:
            continue
        ckpt, status = resolve_local_checkpoint(m)
        if ckpt is None or status in ("MISSING", "[PENDING]"):
            continue
        leg_n, new_n = episode_breakdown(m["id"])
        need = max(0, args.num_episodes - (0 if args.fresh else leg_n + new_n))
        if need > 0:
            queue.append((m, leg_n, new_n, need))
    if not queue:
        print("All ready local models already have >= target episodes!")
        return 0
    print(f"\n=== Missing Local Backfill Queue ({len(queue)} models, {sum(q[3] for q in queue)} episodes total) ===")
    for m, leg_n, new_n, need in queue:
        note = f"  [!] {m['note']}" if m.get("note") else ""
        print(f"  - {m['id']:26s} have {leg_n + new_n:2d}/{args.num_episodes} ({leg_n}+{new_n}) -> need {need:2d}{note}")
    for idx, (m, leg_n, new_n, need) in enumerate(queue, 1):
        print(f"\n[{idx}/{len(queue)}] Next: {m['id']} · {m['label']} (need {need} episodes)")
        if m.get("note"):
            print(f"  NOTE: {m['note']}")
        if not args.dry_run:
            ans = input("  Press [Enter] to start recording, 's' to skip, 'q' to quit: ").strip().lower()
            if ans == "q":
                print("Stopped backfill queue.")
                return 0
            if ans == "s":
                print(f"Skipped {m['id']}.")
                continue
        rc = cmd_run(common, m, args)
        if rc != 0:
            return rc
    return 0


def main() -> None:
    common, models = load_registry()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true")
    p.add_argument("--no-ssh", action="store_true", help="--list: skip the read-only remote checkpoint check")
    p.add_argument("--run", nargs="+", metavar="ID", help="model id(s) or leading tag (01, 04b, 10c), or 'all'")
    p.add_argument("--run-missing-local", action="store_true", help="interactively backfill all local models < target episodes")
    p.add_argument("--include-optional", action="store_true", help="include optional extra models (04b/04c) in --run-missing-local")
    p.add_argument("--num_episodes", type=int, default=common["num_episodes"])
    p.add_argument("--episode_time_s", type=float, default=common["episode_time_s"])
    p.add_argument("--reset_time_s", type=float, default=common["reset_time_s"])
    p.add_argument("--port", default=PORT_DEFAULT)
    p.add_argument("--server_address", default="127.0.0.1:8091")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--print-server", dest="print_server", action="store_true")
    p.add_argument("--alt-server", dest="alt_server", action="store_true", help="pi05: use alt_server_args (rtc=false)")
    p.add_argument("--fresh", action="store_true", help="ignore already recorded episodes")
    args = p.parse_args()
    for k in ("episode_time_s", "reset_time_s"):  # print 30 rather than 30.0 in the commands
        v = getattr(args, k)
        setattr(args, k, int(v) if v == int(v) else v)

    if args.list:
        cmd_list(common, models, args.no_ssh)
    if args.run_missing_local:
        sys.exit(cmd_run_missing_local(common, models, args))
    if args.run:
        ms = models if args.run == ["all"] else [find_model(models, k) for k in args.run]
        if len(ms) > 1 and not args.dry_run:
            raise SystemExit("run one model at a time on the real robot (multiple ids only with --dry_run)")
        if args.alt_server and any(m["mode"] == "remote" and "alt_server_args" not in m for m in ms):
            raise SystemExit("--alt-server: model has no alt_server_args")
        rc = [cmd_run(common, m, args) for m in ms]
        sys.exit(max(rc))
    if not (args.list or args.run or args.run_missing_local):
        p.print_help()


if __name__ == "__main__":
    main()
