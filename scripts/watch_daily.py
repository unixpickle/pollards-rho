#!/usr/bin/env python3
"""Watch for a new daily ecdlp-80 challenge and solve + submit it.

Polls GET https://ecdlp.live/api/curve/ecdlp-80 every --interval
seconds (default 120). Only acts on a challenge whose beacon
utcDate is newer than the baseline date recorded at startup (i.e.
the challenge that was current when the watcher started -- "today's"
challenge). On a new challenge it:

  1. skips if unixpickle already has a verified entry for the round,
  2. runs the Metal solver (.build/release/metal-rho) against the
     new Q, streaming output to a per-round log file,
  3. verifies x*G == Q locally, then
  4. signs and submits via scripts/ecdlp_sign.py.

With --start-at HH:MM, polling begins at that local wall-clock time
(if it has already passed, polling starts immediately).

State is kept in --state (JSON) so a restarted watcher does not
re-solve or re-submit a round it already handled.

Usage:
    python3 scripts/watch_daily.py --start-at 18:50
    python3 scripts/watch_daily.py --dry-run   # poll once, solve nothing
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ecdlp_sign import scalar_mul  # noqa: E402

API_URL = "https://ecdlp.live/api/curve/ecdlp-80"
SIGNER = os.path.join(HERE, "ecdlp_sign.py")


def log(msg):
    print(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}",
          flush=True)


def http_get_json(url):
    req = urllib.request.Request(
        url, headers={"User-Agent": "metal-rho-daily-watch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def fetch_challenge():
    data = http_get_json(API_URL)
    beacon = data["beacon"]
    pub = data["curve"]["publicKey"]
    return {
        "round": beacon["round"],
        "utc_date": beacon["utcDate"],
        "x_hex": pub["xHex"],
        "y_hex": pub["yHex"],
        "compressed_hex": pub["compressedHex"],
        "daily_entries": data.get("dailyEntries", []),
    }


def load_state(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(path, state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def wait_until_start(start_at):
    if not start_at:
        return
    hh, mm = map(int, start_at.split(":"))
    target = datetime.datetime.now().replace(hour=hh, minute=mm,
                                             second=0, microsecond=0)
    if target <= datetime.datetime.now():
        log(f"--start-at {start_at} already passed; starting now")
        return
    log(f"waiting until {start_at} local before first poll")
    while datetime.datetime.now() < target:
        time.sleep(min(30, (target - datetime.datetime.now()).total_seconds()))


def solve_and_submit(ch, state, args):
    """Run the solver for `ch`; return True if submitted (or already is)."""
    round_ = ch["round"]
    for entry in ch["daily_entries"]:
        if entry.get("handle") == args.handle:
            log(f"round {round_}: {args.handle} already submitted "
                f"(id {entry.get('id')}); skipping")
            state.setdefault("submitted_rounds", []).append(round_)
            return True

    binary = os.path.join(ROOT, ".build", "release", "metal-rho")
    if not os.path.exists(binary):
        log(f"solver binary missing: {binary} (run `swift build -c release`)")
        return False
    state_dir = os.path.join(ROOT, ".daily-watch")
    os.makedirs(state_dir, exist_ok=True)
    log_path = os.path.join(state_dir, f"round-{round_}.log")
    ckpt_path = os.path.join(state_dir, f"round-{round_}.bin")
    attempts = state.setdefault("attempts", {}).get(str(round_), 0)
    state["attempts"][str(round_)] = attempts + 1
    save_state(args.state, state)

    cmd = [binary, "--q", ch["x_hex"], "--threads", str(args.threads),
           "--steps", str(args.steps), "--k", str(args.k),
           "--checkpoint", ckpt_path, "--progress-every", "1000"]
    if attempts == 0:
        cmd.append("--fresh")
    log(f"round {round_} ({ch['utc_date']}): solving with {' '.join(cmd)}")
    log(f"  output -> {log_path}")
    found = None
    elapsed_s = None
    with open(log_path, "a") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT,
                                text=True, cwd=ROOT)
        # Stream the log back to this process's stdout while it runs.
        with open(log_path) as tail:
            while proc.poll() is None:
                line = tail.readline()
                if line:
                    print(line, end="", flush=True)
                    m = re.search(r"FOUND x = 0x([0-9a-fA-F]+)", line)
                    if m:
                        found = m.group(1)
                    m = re.search(r"elapsed: ([\d.]+)s", line)
                    if m:
                        elapsed_s = float(m.group(1))
                else:
                    time.sleep(1)
            # Drain any remaining output. Must stay inside the
            # `with open(log_path) as tail:` block: iterating a closed
            # file raises ValueError and skips verification/submission.
            for line in tail:
                print(line, end="", flush=True)
                m = re.search(r"FOUND x = 0x([0-9a-fA-F]+)", line)
                if m:
                    found = m.group(1)
                m = re.search(r"elapsed: ([\d.]+)s", line)
                if m:
                    elapsed_s = float(m.group(1))
    if proc.returncode != 0 or not found:
        log(f"round {round_}: solver exited {proc.returncode} "
            f"without FOUND; will retry on next poll")
        return False

    # Local verification: x*G must equal the challenge Q.
    try:
        point = scalar_mul(int(found, 16))
    except Exception as exc:
        log(f"round {round_}: local verification failed ({exc}); not submitting")
        return False
    if (format(point[0], "x") != ch["x_hex"].lower()
            or format(point[1], "x") != ch["y_hex"].lower()):
        log(f"round {round_}: x*G != Q; not submitting")
        return False
    log(f"round {round_}: local verification PASS (x={found})")

    if args.dry_run:
        log(f"round {round_}: dry-run; would submit x={found}")
        return True

    compute_ms = int(elapsed_s * 1000) if elapsed_s is not None else None
    cmd = [sys.executable, SIGNER, "--x", "0x" + found, "--round",
           str(round_), "--handle", args.handle, "--submit",
           "https://ecdlp.live", "--public-key-hex", ch["compressed_hex"]]
    if compute_ms is not None:
        cmd += ["--compute-ms", str(compute_ms)]
    log(f"submitting: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout, end="")
    print(result.stderr, end="")
    if result.returncode != 0:
        log(f"round {round_}: submission failed; will retry on next poll")
        return False
    state.setdefault("submitted_rounds", []).append(round_)
    save_state(args.state, state)
    log(f"round {round_}: submitted as {args.handle}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", default="18:50",
                    help="local HH:MM to begin polling (default 18:50)")
    ap.add_argument("--interval", type=int, default=120,
                    help="poll interval in seconds (default 120)")
    ap.add_argument("--handle", default="unixpickle")
    ap.add_argument("--threads", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--state", default=os.path.join(
        ROOT, ".daily-watch", "state.json"))
    ap.add_argument("--dry-run", action="store_true",
                    help="poll and solve, but never submit")
    args = ap.parse_args()

    state = load_state(args.state)
    if "baseline_date" not in state:
        try:
            state["baseline_date"] = fetch_challenge()["utc_date"]
        except Exception as exc:
            state["baseline_date"] = datetime.datetime.now(
                datetime.timezone.utc).strftime("%Y-%m-%d")
            log(f"baseline fetch failed ({exc}); using current UTC date "
                f"{state['baseline_date']}")
        log(f"baseline date: {state['baseline_date']} "
            f"(only newer challenges will be solved)")
        save_state(args.state, state)

    wait_until_start(args.start_at)
    while True:
        try:
            ch = fetch_challenge()
        except Exception as exc:
            log(f"poll failed: {exc}")
            ch = None
        if ch:
            log(f"poll: utc_date={ch['utc_date']} round={ch['round']} "
                f"(baseline {state['baseline_date']})")
            if ch["utc_date"] > state["baseline_date"]:
                if str(ch["round"]) in state.get("in_flight", []):
                    log(f"round {ch['round']} already in flight; skipping")
                else:
                    state.setdefault("in_flight", []).append(str(ch["round"]))
                    save_state(args.state, state)
                    try:
                        solve_and_submit(ch, state, args)
                    except Exception as exc:
                        log(f"round {ch['round']}: error: {exc}")
                    finally:
                        # Clear in_flight so a failed solve is retried on
                        # the next poll (a successful one is recorded in
                        # submitted_rounds, and the API dailyEntries check
                        # guards against duplicates on restart).
                        state["in_flight"] = [
                            r for r in state.get("in_flight", [])
                            if r != str(ch["round"])]
                        save_state(args.state, state)
            if args.dry_run:
                return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
