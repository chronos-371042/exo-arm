"""exoarm command-line interface.

    exoarm info                         versions, config, device verification status
    exoarm stream    ...                live signal monitor (health, quality, mu/beta power)
    exoarm calibrate ...                run the MI calibration protocol and save a profile
    exoarm run       ...                closed loop: signal -> decoder -> safety -> arm
    exoarm faults                       safety stop + fault-injection campaign (simulation)
    exoarm evaluate  offline|replay|closed-loop
    exoarm dataset   fetch physionet|bnci2a
    exoarm urdf      --out arm.urdf
    exoarm render    --out frame.png [--demo grasp]

Every signal-related output is prefixed with its origin (REAL / RECORDED / SYNTHETIC).
Commands to physical hardware are disabled unless the configuration enables them AND
--enable-hardware-actuation is given AND the operator confirms interactively that a
physical emergency stop is installed and that nobody is wearing the device.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import sys
import time
from pathlib import Path

import numpy as np

from exoarm.core.config import MODELS_DIR, PROJECT_ROOT, deep_merge, load_config, load_yaml
from exoarm.core.types import ConnectionState, Intent, RobotCommand, SignalOrigin

KEYMAP = {
    "w": RobotCommand.EXTEND, "s": RobotCommand.RETRACT, "a": RobotCommand.MOVE_LEFT,
    "d": RobotCommand.MOVE_RIGHT, "r": RobotCommand.MOVE_UP, "f": RobotCommand.MOVE_DOWN,
    "g": RobotCommand.GRASP, "t": RobotCommand.RELEASE,
}
HELP_KEYS = ("keys: [space] STOP (independent stop input)  u release stop input  o operator reset\n"
             "      x arm  c activate  p pause(READY)  z disarm  q quit\n"
             "      manual: w extend  s retract  a left  d right  r up  f down  g grasp  t release")
CONFIRM_PHRASE = "PHYSICAL ESTOP INSTALLED AND DEVICE NOT WORN"


# ------------------------------------------------------------------ helpers
def _cfg(args) -> dict:
    cfg = load_config()
    if getattr(args, "config", None):
        cfg = deep_merge(cfg, load_yaml(Path(args.config)))
    return cfg


def _banner(origin: SignalOrigin | str) -> str:
    o = origin.value if isinstance(origin, SignalOrigin) else str(origin)
    return f"[{o.upper()}]"


def _parse_subjects(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _make_source(args, clock=None):
    """Build a SignalSource from --source and friends. Origin is always explicit."""
    from exoarm.core.clock import WallClock
    clock = clock or WallClock()
    kind = args.source
    if kind == "synthetic":
        from exoarm.signal.synthetic import SyntheticConfig, SyntheticMISource
        sched = None
        if getattr(args, "imagery", None):
            seq = [Intent(x) for x in args.imagery.split(",")]
            period = args.imagery_period
            sched = lambda t: seq[int(t // period) % len(seq)]  # noqa: E731
        return SyntheticMISource(SyntheticConfig(seed=args.seed, session=args.session, run=args.run_seed),
                                 schedule=sched, clock=clock)
    if kind == "brainflow":
        from exoarm.signal.brainflow_source import BrainFlowSource
        return BrainFlowSource(board_id=args.board_id, serial_port=args.serial_port or "",
                               mac_address=args.mac or "", clock=clock)
    if kind == "file":
        from exoarm.signal.file_source import open_file_source
        origin = SignalOrigin(args.origin) if args.origin else None
        return open_file_source(args.path, origin=origin, clock=clock, realtime=True)
    raise SystemExit(f"unknown source {kind}")


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", choices=("synthetic", "brainflow", "file"), default="synthetic")
    p.add_argument("--seed", type=int, default=11, help="synthetic subject seed")
    p.add_argument("--session", type=int, default=0, help="synthetic session (drift)")
    p.add_argument("--run-seed", type=int, default=1, help="synthetic noise realisation")
    p.add_argument("--imagery", help="synthetic ground truth, e.g. rest,left_hand,right_hand")
    p.add_argument("--imagery-period", type=float, default=8.0)
    p.add_argument("--board-id", type=int, default=None,
                   help="BrainFlow board id (default -1 = BrainFlow synthetic board; 0 = OpenBCI Cyton)")
    p.add_argument("--serial-port")
    p.add_argument("--mac")
    p.add_argument("--path", help="EDF/CSV file for --source file")
    p.add_argument("--origin", choices=[o.value for o in SignalOrigin],
                   help="declared origin of a CSV file (required for CSV without header)")


class _Keys:
    """Non-blocking single-key reader (raw TTY) or scripted keys for automation."""

    def __init__(self, script: str | None):
        self.script = sorted(((float(t), k) for t, k in (x.split(":", 1) for x in script.split(","))),
                             key=lambda x: x[0]) if script else None
        self.tty = sys.stdin.isatty() and self.script is None
        self._old = None

    def __enter__(self):
        if self.tty:
            import termios
            import tty
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        if self._old is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)

    def poll(self, t: float) -> list[str]:
        if self.script is not None:
            out = [k for tt, k in self.script if tt <= t]
            self.script = [(tt, k) for tt, k in self.script if tt > t]
            return [" " if k == "space" else k for k in out]
        if not self.tty:
            return []
        out = []
        while select.select([sys.stdin], [], [], 0)[0]:
            out.append(sys.stdin.read(1))
        return out


# --------------------------------------------------------------------- info
def cmd_info(args) -> int:
    import brainflow
    import mne
    import mujoco
    import pyriemann
    import scipy
    import sklearn
    from exoarm.hardware.devices import DEVICES
    cfg = _cfg(args)
    print("EXO ARM - Neural Interface System v0.1")
    print(f"project root     : {PROJECT_ROOT}")
    from importlib.metadata import version
    print("versions         : " + ", ".join(f"{m.__name__} {version(m.__name__.replace('sklearn', 'scikit-learn'))}"
                                         for m in (np, scipy, sklearn, mne, pyriemann, brainflow, mujoco)))
    hw = cfg.get("hardware", {})
    print(f"hardware actuation: {'ENABLED in config' if hw.get('enable_actuation') else 'disabled'} "
          f"(also requires --enable-hardware-actuation + interactive confirmation)")
    print(f"decoder          : {cfg['decoder']}")
    print("devices (verified = tested against the physical device by this project):")
    for k, d in DEVICES.items():
        print(f"  {k:28s} verified={str(d.verified):5s} {d.role}: {d.notes}")
    profs = sorted(p.parent.name for p in Path(MODELS_DIR).glob("*/LATEST"))
    print(f"saved profiles   : {profs or 'none'}")
    ds = PROJECT_ROOT / "datasets"
    print(f"datasets         : {[p.name for p in ds.iterdir() if p.is_dir()] if ds.exists() else 'none'}")
    return 0


# ------------------------------------------------------------------- stream
def cmd_stream(args) -> int:
    from exoarm.filter.design import OnlineFilter, mi_filter_bank
    from exoarm.filter.quality import QualityAssessor
    from exoarm.filter.spectral import band_powers
    from exoarm.signal.buffer import RingBuffer
    src = _make_source(args)
    info = src.info
    print(f"{_banner(info.origin)} {info.device}  fs={info.fs:g} Hz  channels={len(info.ch_names)}")
    print("  " + " ".join(f"{n}:{t.value}" for n, t in zip(info.ch_names, info.ch_types)))
    broad, _ = mi_filter_bank(info.fs, _cfg(args).get("filter", {}))
    filt = OnlineFilter(broad, info.n_channels, settle_samples=int(info.fs))
    win = int(2 * info.fs)
    buf, raw = RingBuffer(info.n_channels, win), RingBuffer(info.n_channels, win)
    qa = QualityAssessor(info)
    eeg = [i for i, t in enumerate(info.ch_types) if t.value == "eeg"]
    names = [info.ch_names[i] for i in eeg]
    c3 = names.index("C3") if "C3" in names else 0
    c4 = names.index("C4") if "C4" in names else min(1, len(names) - 1)
    src.start()
    t_end = time.monotonic() + args.seconds
    next_print = time.monotonic() + 1.0
    gaps = 0
    try:
        while time.monotonic() < t_end:
            ch = src.read()
            if ch is not None:
                buf.push(filt.process(ch.data), ch.timestamps)
                raw.push(ch.data, ch.timestamps)
                gaps += ch.gap_samples
            if time.monotonic() >= next_print:
                next_print += 1.0
                h = src.health
                line = f"{_banner(info.origin)} state={h.state.value} rx={h.samples_received} gaps={gaps}"
                if len(buf) >= win and filt.settled:
                    x, _ = buf.latest(win)
                    r, _ = raw.latest(win)
                    rep = qa.assess(x, gap_samples=gaps, raw=r)
                    bp = band_powers(x[eeg], info.fs, relative=True)
                    mu, beta = bp["mu"], bp["beta"]
                    line += (f" quality={rep.score:.2f}{'' if rep.ok else ' BAD'}"
                             f" mu(C3/C4)={mu[c3]:.2f}/{mu[c4]:.2f} beta(C3/C4)={beta[c3]:.2f}/{beta[c4]:.2f}")
                    if rep.reasons:
                        line += " | " + "; ".join(rep.reasons[:3])
                    gaps = 0
                print(line, flush=True)
                if h.state in (ConnectionState.ENDED, ConnectionState.ERROR):
                    break
            time.sleep(0.01)
    finally:
        src.stop()
    return 0


# ---------------------------------------------------------------- calibrate
def cmd_calibrate(args) -> int:
    from exoarm.calibration.dataset import epochs_from_recordings
    from exoarm.calibration.profile import save_profile, train_profile
    from exoarm.calibration.protocol import CalibrationProtocol, ProtocolConfig
    from exoarm.core.clock import VirtualClock, WallClock
    classes = tuple(args.classes.split(","))
    proto = CalibrationProtocol(ProtocolConfig(classes=classes, trials_per_class=args.trials, seed=args.protocol_seed,
                                               baseline_s=args.baseline))
    realtime = args.source != "synthetic" or args.realtime
    clock = WallClock() if realtime else VirtualClock()
    if args.source == "synthetic":
        # the synthetic subject follows the cues (ground truth = protocol labels)
        names = {i.value for i in Intent}
        args.imagery = None
        src = _make_source(args, clock)
        src.schedule = lambda t: Intent(proto.label_at(t)) if proto.label_at(t) in names else Intent.REST
    else:
        src = _make_source(args, clock)
    print(f"{_banner(src.info.origin)} calibration on {src.info.device}: {len(classes)} classes x "
          f"{args.trials} trials, ~{proto.duration / 60:.1f} min")
    if src.info.origin is SignalOrigin.SYNTHETIC:
        print("  NOTE: synthetic signal - the resulting profile says nothing about real EEG decoding.")
    cue = (lambda label: print(f"  cue: {label.upper()}", flush=True)) if realtime else None
    sleep = time.sleep if realtime else clock.advance
    src.start()
    try:
        rec = proto.run(src, sleep, args.user, args.session_name, cue=cue)
    finally:
        src.stop()
    es = epochs_from_recordings([rec], classes, step_s=0.5)
    prof = train_profile(es, args.user, args.pipeline or _cfg(args)["decoder"]["pipeline"], validate=True)
    cv = prof.meta.cv_metrics
    print(f"{_banner(prof.origin)} trial-grouped 5-fold CV: balanced accuracy "
          f"{cv['classification']['balanced_accuracy']:.3f}, rejection rate "
          f"{cv['with_rejection']['rejection_rate']:.2f}, accuracy on accepted "
          f"{cv['with_rejection']['accuracy_accepted']:.3f}")
    print(f"  excluded channels: {[prof.meta.ch_names[i] for i in prof.meta.excluded_channels]}")
    if not args.no_save:
        d = save_profile(prof, Path(args.models_dir))
        print(f"  saved profile: {d}")
    return 0


# ---------------------------------------------------------------------- run
def _build_transport(args, cfg, sup):
    """Physical transports are created with actuation disabled unless every gate passes."""
    if args.transport == "sim":
        return None
    hw = cfg.get("hardware", {})
    enable = False
    if args.enable_hardware_actuation:
        if not hw.get("enable_actuation"):
            raise SystemExit("refused: hardware.enable_actuation is false in the configuration")
        if not sys.stdin.isatty():
            raise SystemExit("refused: hardware actuation needs an interactive operator confirmation")
        print("Hardware actuation requested. A hard-wired emergency stop that cuts actuator power must be\n"
              "installed and within reach. Software stop is NOT a substitute. Never test on a worn device.")
        typed = input(f'Type exactly "{CONFIRM_PHRASE}" to continue: ')
        if typed.strip() != CONFIRM_PHRASE:
            raise SystemExit("refused: confirmation phrase not entered")
        enable = True
    from exoarm.transport import links
    kw = dict(verifier=sup.verifier, actuation_enabled=enable)
    if args.transport == "serial":
        t = links.SerialTransport(args.port, baudrate=args.baud, **kw)
    elif args.transport == "udp":
        t = links.UdpTransport(args.host, args.udp_port, **kw)
    elif args.transport == "mqtt":
        t = links.MqttTransport(args.host, port=args.mqtt_port, **kw)
    elif args.transport == "ble":
        t = links.BleTransport(args.address, cmd_char=args.cmd_char, tel_char=args.tel_char, **kw)
    else:
        raise SystemExit(f"unknown transport {args.transport}")
    print(f"transport {args.transport}: actuation {'ENABLED' if enable else 'DISABLED (telemetry only)'}")
    return t


def _load_or_make_profile(args, source):
    from exoarm.calibration.profile import load_profile
    if args.profile:
        return load_profile(Path(args.profile))
    if source.info.origin is SignalOrigin.SYNTHETIC and args.source == "synthetic":
        from exoarm.evaluation.closed_loop import synthetic_profile
        print("[SYNTHETIC] no --profile given: calibrating a synthetic profile (virtual time)...")
        return synthetic_profile(seed=args.seed, pipeline=args.pipeline or _cfg(args)["decoder"]["pipeline"])
    raise SystemExit("a --profile calibrated on this signal source is required")


def cmd_run(args) -> int:
    from exoarm.core.clock import VirtualClock, WallClock
    from exoarm.decoder.online import DecoderConfig, OnlineDecoder
    from exoarm.feedback.bus import AudioSink, ConsoleSink
    from exoarm.safety.states import SafetyState
    from exoarm.system import ExoArmSystem
    cfg = _cfg(args)
    clock = WallClock() if args.realtime or args.view or args.source != "synthetic" or args.transport != "sim" \
        else VirtualClock()
    realtime = isinstance(clock, WallClock)

    # transport needs the supervisor's verifier: build the system first with sim, then swap if needed
    system = ExoArmSystem(cfg, clock=clock)
    if args.transport != "sim":
        t = _build_transport(args, cfg, system.sup)
        system = ExoArmSystem(cfg, clock=clock, transport=t)  # new supervisor -> rebuild with its verifier
        t.verifier = system.sup.verifier
    if args.verbose:
        system.feedback.add(ConsoleSink())
    if args.audio:
        system.feedback.add(AudioSink())

    decoder = None
    if not args.manual_only:
        src = _make_source(args, clock)
        prof = _load_or_make_profile(args, src)
        decoder = OnlineDecoder(prof, src, DecoderConfig.from_dict(cfg.get("decoder")))
        src.start()
        system.attach_decoder(decoder)
        print(f"{_banner(src.info.origin)} decoder: {prof.meta.pipeline} classes={prof.meta.classes} "
              f"(profile origin {prof.origin.value}, user {prof.meta.user})")
        if args.adapt:
            decoder.begin_adaptation(args.adapt)
            print(f"  session adaptation: rest for {args.adapt:.0f} s (all decisions rejected meanwhile)")

    viewer = None
    if args.view:
        if system.sim is None:
            raise SystemExit("--view needs the simulator transport")
        import mujoco.viewer
        try:
            viewer = mujoco.viewer.launch_passive(system.sim.model, system.sim.data)
        except RuntimeError as e:
            raise SystemExit(f"{e}\nOn macOS the viewer needs mjpython:  .venv/bin/mjpython -m exoarm.cli run --view\n"
                             "(see README: uv-managed Python also needs DYLD_LIBRARY_PATH; use --frames as a "
                             "GUI-free alternative)")

    print(HELP_KEYS)
    t0 = clock()
    last_status = -1.0
    last_frame = -1e9
    n_frames = 0
    if args.frames:
        if system.sim is None:
            raise SystemExit("--frames needs the simulator transport")
        Path(args.frames).mkdir(parents=True, exist_ok=True)
    n_steps = int(round(args.seconds / system.dt))
    with _Keys(args.script) as keys, contextlib.ExitStack() as stack:
        if viewer is not None:
            stack.callback(viewer.close)
        for _ in range(n_steps):
            w = time.perf_counter()
            t = clock() - t0
            for k in keys.poll(t):
                if k == "q":
                    n_steps = 0
                    break
                _handle_key(system, k)
            if n_steps == 0:
                break
            system.step()
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
            if args.frames and t - last_frame >= args.frame_every:
                last_frame = t
                system.sim.render(str(Path(args.frames) / f"frame_{n_frames:04d}.png"), 640, 480)
                n_frames += 1
            if t - last_status >= args.status_every:
                last_status = t
                print(_status_line(system, decoder, t), flush=True)
            if realtime:
                time.sleep(max(0.0, system.dt - (time.perf_counter() - w)))
    if decoder is not None:
        decoder.source.stop()
    m = system.metrics
    summary = {
        "duration_s": round(clock() - t0, 2), "final_state": system.sup.state.value,
        "decisions": len(m.intents),
        "rejected": int(sum(e.rejected for e in m.intents)),
        "confirmed_intents": len(m.confirmed),
        "commands": [(round(t, 2), c.value, s.value, a) for t, c, s, a in m.commands][-20:],
        "transitions": [(round(tr.t - t0, 2), tr.src.value, tr.dst.value, tr.reason) for tr in system.sup.sm.history],
        "loop_ms_p99": 1000 * float(np.percentile(m.loop_time_s, 99)) if m.loop_time_s else None,
    }
    if args.frames:
        summary["frames"] = {"dir": args.frames, "count": n_frames}
    if args.render_end and system.sim is not None:
        system.sim.render(args.render_end)
        summary["render"] = args.render_end
    print(json.dumps(summary, indent=1))
    return 0 if system.sup.state is not SafetyState.FAULT else 2


def _handle_key(system, k: str) -> None:
    sup = system.sup
    if k == " ":
        system.press_stop()
    elif k == "u":
        system.stop_key.release()
    elif k == "o":
        sup.reset()
    elif k == "x":
        sup.arm()
    elif k == "c":
        sup.activate()
    elif k == "p":
        sup.pause()
    elif k == "z":
        sup.disarm()
    elif k in KEYMAP:
        system.manual(KEYMAP[k])


def _status_line(system, decoder, t: float) -> str:
    tel = system.telemetry
    q = np.degrees(tel.joint.q) if tel is not None else None
    s = f"t={t:6.1f}s state={system.sup.state.value:11s}"
    if q is not None:
        s += " q=[" + ",".join(f"{v:6.1f}" for v in q) + f"] grip={tel.joint.gripper:.2f}"
        if tel.holding_object:
            s += f" holding={tel.holding_object}"
    if decoder is not None and decoder.history:
        e = decoder.history[-1]
        s += f" | {_banner(e.origin)} {e.intent.value} conf={e.confidence:.2f} q={e.quality:.2f}"
        if e.reject_reason:
            s += f" ({e.reject_reason[:40]})"
    return s


# ------------------------------------------------------------------- faults
def cmd_faults(args) -> int:
    from exoarm.evaluation.closed_loop import fault_campaign, stop_campaign
    print("[SIMULATION] stop response:")
    print(json.dumps(stop_campaign(n=args.n), indent=1, default=float))
    print("[SIMULATION] fault injection:")
    print(json.dumps(fault_campaign(), indent=1, default=float))
    return 0


# ----------------------------------------------------------------- evaluate
def cmd_evaluate(args) -> int:
    from exoarm.evaluation.datasets import PHYSIONET_BAD_SUBJECTS
    subjects = _parse_subjects(args.subjects)
    if args.what == "replay" or args.dataset == "physionet":
        dropped = [s for s in subjects if s in PHYSIONET_BAD_SUBJECTS]
        subjects = [s for s in subjects if s not in PHYSIONET_BAD_SUBJECTS]
        if dropped:
            print(f"excluding PhysioNet subjects with known recording irregularities: {dropped}")
    if args.what == "offline":
        from exoarm.evaluation import offline
        pipes = tuple(args.pipelines.split(",")) if args.pipelines else offline.PIPELINES
        p = offline.run(args.dataset, subjects, pipes, n_jobs=args.jobs)
    elif args.what == "replay":
        from exoarm.evaluation import online_replay
        p = online_replay.run(subjects, n_jobs=args.jobs)
    else:
        from exoarm.evaluation import closed_loop
        p = closed_loop.run(args.seconds)
    print(f"results written to {p}")
    print(json.dumps(json.loads(Path(p).read_text()).get("summary", {}), indent=1)[:4000])
    return 0


def cmd_dataset(args) -> int:
    from exoarm.evaluation import datasets
    subs = _parse_subjects(args.subjects)
    for s in subs:
        if args.name == "physionet":
            datasets.physionet_recordings(s)
        else:
            for sess in ("T", "E"):
                datasets.fetch_bnci2a(s, sess)
        print(f"{args.name} subject {s}: ok", flush=True)
    return 0


def cmd_urdf(args) -> int:
    from exoarm.kinematics.arm import ArmSpec
    from exoarm.kinematics.urdf import to_urdf
    xml = to_urdf(ArmSpec.from_config(_cfg(args)))
    if args.out:
        Path(args.out).write_text(xml)
        print(f"wrote {args.out}")
    else:
        print(xml)
    return 0


def cmd_render(args) -> int:
    from exoarm.core.clock import VirtualClock
    from exoarm.system import ExoArmSystem
    system = ExoArmSystem(_cfg(args), clock=VirtualClock())
    system.run(0.5)
    frames = []
    if args.demo == "grasp":
        system.sup.arm()
        system.sup.activate()
        seq = [RobotCommand.GRASP]
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for c in seq:
            system.manual(c)
        for k in range(int(args.seconds / 0.5)):
            system.run(0.5)
            f = out / f"frame_{k:03d}.png"
            system.sim.render(str(f))
            frames.append(str(f))
        tel = system.telemetry
        print(json.dumps({"frames": len(frames), "dir": str(out), "holding": tel.holding_object,
                          "state": system.sup.state.value}, indent=1))
    else:
        system.sim.render(args.out)
        print(f"wrote {args.out}")
    return 0


# --------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="exoarm", description="EXO ARM - Neural Interface System v0.1")
    ap.add_argument("--config", help="YAML file deep-merged over configs/system.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info").set_defaults(fn=cmd_info)

    p = sub.add_parser("stream", help="live signal monitor")
    _add_source_args(p)
    p.add_argument("--seconds", type=float, default=10.0)
    p.set_defaults(fn=cmd_stream)

    p = sub.add_parser("calibrate", help="motor-imagery calibration -> user profile")
    _add_source_args(p)
    p.add_argument("--user", required=True)
    p.add_argument("--session-name", default="s1")
    p.add_argument("--classes", default="rest,left_hand,right_hand")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--baseline", type=float, default=20.0)
    p.add_argument("--protocol-seed", type=int, default=0)
    p.add_argument("--pipeline", help="default: decoder.pipeline from the configuration")
    p.add_argument("--realtime", action="store_true", help="synthetic: run in wall-clock time with cues")
    p.add_argument("--models-dir", default=str(MODELS_DIR))
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("run", help="closed loop with simulator (default) or transport")
    _add_source_args(p)
    p.add_argument("--profile", help="profile directory (models/<user>)")
    p.add_argument("--pipeline", help="for the auto synthetic profile (default: configuration)")
    p.add_argument("--manual-only", action="store_true", help="no decoder: keyboard control only")
    p.add_argument("--adapt", type=float, default=0.0, help="session adaptation rest baseline (s)")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--view", action="store_true", help="MuJoCo viewer (macOS: run under mjpython)")
    p.add_argument("--script", help='scripted keys "t:key,..." e.g. "1:x,1.2:c,2:d,4:space"')
    p.add_argument("--status-every", type=float, default=1.0)
    p.add_argument("--render-end", help="write a PNG of the final scene")
    p.add_argument("--frames", help="directory: write offscreen PNG frames during the run (no GUI needed)")
    p.add_argument("--frame-every", type=float, default=0.5)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--audio", action="store_true", help="earcons via afplay")
    p.add_argument("--transport", choices=("sim", "serial", "udp", "mqtt", "ble"), default="sim")
    p.add_argument("--port", help="serial device")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--udp-port", type=int, default=9870)
    p.add_argument("--mqtt-port", type=int, default=1883)
    p.add_argument("--address", help="BLE address")
    p.add_argument("--cmd-char")
    p.add_argument("--tel-char")
    p.add_argument("--enable-hardware-actuation", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("faults", help="stop-response and fault-injection campaign (simulation)")
    p.add_argument("--n", type=int, default=20)
    p.set_defaults(fn=cmd_faults)

    p = sub.add_parser("evaluate", help="benchmarks -> results/*.json")
    p.add_argument("what", choices=("offline", "replay", "closed-loop"))
    p.add_argument("--dataset", choices=("physionet", "bnci2a"), default="bnci2a")
    p.add_argument("--subjects", default="1-9")
    p.add_argument("--pipelines")
    p.add_argument("--jobs", type=int)
    p.add_argument("--seconds", type=float, default=180.0)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("dataset", help="download public datasets into datasets/")
    p.add_argument("action", choices=("fetch",))
    p.add_argument("name", choices=("physionet", "bnci2a"))
    p.add_argument("--subjects", default="1")
    p.set_defaults(fn=cmd_dataset)

    p = sub.add_parser("urdf", help="export the arm model as URDF")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_urdf)

    p = sub.add_parser("render", help="offscreen render of the simulator scene")
    p.add_argument("--out", required=True, help="PNG file, or a directory with --demo")
    p.add_argument("--demo", choices=("grasp",))
    p.add_argument("--seconds", type=float, default=8.0)
    p.set_defaults(fn=cmd_render)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
