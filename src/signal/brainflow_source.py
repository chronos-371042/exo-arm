"""BrainFlow-backed acquisition (OpenBCI Cyton/Ganglion, Synthetic Board, ...).

Verified in this repository: BoardIds.SYNTHETIC_BOARD only (no amplifier was
available). Other board ids use the same BrainFlow calls but are UNVERIFIED.

Note: the BrainFlow synthetic board emits generic sine/noise test signals on the
same channel indices it labels EEG, EMG and EOG. It is useful for transport/latency
testing, not for motor-imagery decoding.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from exoarm.core.types import ChannelType, SignalOrigin, now
from exoarm.signal.base import SignalChunk, SignalSource, StreamInfo, detect_counter_gaps

try:
    from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
except ImportError:  # pragma: no cover
    BoardShim = None


def origin_for_board(board_id: int) -> SignalOrigin:
    if board_id in (BoardIds.SYNTHETIC_BOARD.value,):
        return SignalOrigin.SYNTHETIC
    if board_id in (BoardIds.PLAYBACK_FILE_BOARD.value,):
        return SignalOrigin.RECORDED
    return SignalOrigin.REAL


class BrainFlowSource(SignalSource):
    def __init__(self, board_id: int | None = None, serial_port: str = "", mac_address: str = "",
                 ip_address: str = "", ip_port: int = 0, file: str = "", master_board: int | None = None,
                 channel_kind: ChannelType = ChannelType.EEG, clock: Callable[[], float] = now,
                 stall_timeout_s: float = 0.5, ring_seconds: int = 60):
        if BoardShim is None:
            raise RuntimeError("brainflow is not installed")
        board_id = BoardIds.SYNTHETIC_BOARD.value if board_id is None else int(board_id)
        self.board_id = board_id
        p = BrainFlowInputParams()
        p.serial_port, p.mac_address, p.ip_address, p.ip_port, p.file = (
            serial_port, mac_address, ip_address, ip_port, file)
        if master_board is not None:
            p.master_board = master_board
        self.params = p
        desc_id = master_board if board_id == BoardIds.PLAYBACK_FILE_BOARD.value and master_board is not None else board_id
        fs = BoardShim.get_sampling_rate(desc_id)
        getter = {ChannelType.EEG: BoardShim.get_eeg_channels, ChannelType.EMG: BoardShim.get_emg_channels,
                  ChannelType.EOG: BoardShim.get_eog_channels}[channel_kind]
        self.rows = list(getter(desc_id))
        try:
            names = BoardShim.get_eeg_names(desc_id) if channel_kind is ChannelType.EEG else []
        except Exception:
            names = []
        if len(names) != len(self.rows):
            names = [f"{channel_kind.value.upper()}{i + 1}" for i in range(len(self.rows))]
        self.ts_row = BoardShim.get_timestamp_channel(desc_id)
        try:
            self.pkg_row = BoardShim.get_package_num_channel(desc_id)
        except Exception:
            self.pkg_row = None
        info = StreamInfo(fs=float(fs), ch_names=tuple(names), ch_types=tuple([channel_kind] * len(names)),
                          origin=origin_for_board(board_id), device=f"brainflow:{BoardIds(board_id).name}")
        super().__init__(info, stall_timeout_s=stall_timeout_s, clock=clock)
        self.ring_seconds = ring_seconds
        self._board = None
        self._last_pkg: int | None = None

    def _open(self) -> None:
        BoardShim.disable_board_logger()
        self._board = BoardShim(self.board_id, self.params)
        self._board.prepare_session()
        self._board.start_stream(int(self.info.fs * self.ring_seconds))

    def _close(self) -> None:
        b, self._board = self._board, None
        if b is not None:
            try:
                if b.is_prepared():
                    b.stop_stream()
                    b.release_session()
            except Exception:
                pass

    def _pull(self) -> SignalChunk | None:
        raw = self._board.get_board_data()
        if raw.shape[1] == 0:
            return None
        gap = 0
        if self.pkg_row is not None:
            gap = detect_counter_gaps(raw[self.pkg_row], self._last_pkg)
            self._last_pkg = int(raw[self.pkg_row, -1])
        return SignalChunk(data=np.asarray(raw[self.rows], dtype=float), timestamps=raw[self.ts_row].copy(),
                           info=self.info, gap_samples=gap)
