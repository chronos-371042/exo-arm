import numpy as np
import pytest

from exoarm.core.config import load_config
from exoarm.kinematics.arm import ArmKinematics, ArmSpec


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def spec(cfg):
    return ArmSpec.from_config(cfg)


@pytest.fixture(scope="session")
def kin(spec):
    return ArmKinematics(spec)


@pytest.fixture(scope="session")
def synthetic_profile():
    """A decoder profile calibrated on SYNTHETIC data with the full protocol (used by
    integration tests only; says nothing about real EEG)."""
    from exoarm.calibration.dataset import epochs_from_recordings
    from exoarm.calibration.profile import train_profile
    from exoarm.calibration.protocol import CalibrationProtocol, ProtocolConfig
    from exoarm.core.clock import VirtualClock
    from exoarm.signal.synthetic import SyntheticConfig, SyntheticMISource
    from exoarm.core.types import Intent

    clk = VirtualClock()
    proto = CalibrationProtocol(ProtocolConfig(trials_per_class=12, seed=1))
    names = {i.value for i in Intent}
    src = SyntheticMISource(SyntheticConfig(seed=7), clock=clk,
                            schedule=lambda t: Intent(proto.label_at(t)) if proto.label_at(t) in names else Intent.REST)
    src.start()
    rec = proto.run(src, clk.advance, "synthetic-user", "s1")
    es = epochs_from_recordings([rec], ("rest", "left_hand", "right_hand"), step_s=0.5)
    return train_profile(es, "synthetic-user", "tangent_space_lr", validate=False)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
