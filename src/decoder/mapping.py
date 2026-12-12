"""Intent -> robot-command mapping.

EEG motor imagery yields 2-4 reliably separable states, not eleven commands. The
mapping therefore depends on an operating *mode* (selected manually or by the
shared-autonomy layer), e.g. in "reach" mode left/right hand imagery steer the
target, in "grasp" mode both-hands imagery closes the gripper.

STOP can never be produced from a decoded intent: the constructor rejects any
mapping that tries. Stopping is an independent input (see safety.stop_input).
"""
from __future__ import annotations

from exoarm.core.types import Intent, IntentEstimate, RobotCommand

DEFAULT_MODES: dict[str, dict[str, str]] = {
    "planar": {"left_hand": "MOVE_LEFT", "right_hand": "MOVE_RIGHT", "feet": "EXTEND",
               "both_hands": "GRASP", "rest": "IDLE"},
    "vertical": {"left_hand": "MOVE_DOWN", "right_hand": "MOVE_UP", "feet": "RETRACT", "rest": "IDLE"},
    "grasp": {"left_hand": "RELEASE", "right_hand": "GRASP", "rest": "HOLD"},
}


class IntentMapper:
    def __init__(self, modes: dict[str, dict[str, str]] | None = None, mode: str = "planar"):
        modes = modes or DEFAULT_MODES
        self.modes: dict[str, dict[Intent, RobotCommand]] = {}
        for m, table in modes.items():
            conv = {}
            for k, v in table.items():
                cmd = RobotCommand(v)
                if cmd is RobotCommand.STOP:
                    raise ValueError("STOP must not be mapped from a decoded brain signal")
                conv[Intent(k)] = cmd
            if Intent.REJECT in conv:
                raise ValueError("REJECT cannot be mapped to a command")
            self.modes[m] = conv
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise KeyError(mode)
        self.mode = mode

    def map(self, est: IntentEstimate) -> RobotCommand | None:
        """None = no command (rejected or unmapped intent)."""
        if est.rejected:
            return None
        return self.modes[self.mode].get(est.intent)
