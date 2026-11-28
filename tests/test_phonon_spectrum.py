
import numpy as np
import pytest

from surfaces_tools.utils.phonon_spectrum import ir_spectrum


def test_zero_intensity_stretch_in_range():
    modes = [13.966832, 15.025798, 4311.725938]
    axis, values = ir_spectrum(modes, [0, 0, 0])
    assert axis[0] < min(modes) and axis[-1] > max(modes)
    assert np.all(values == 0)


def test_single_negative_frequency_with_ir_weight():
    axis, values = ir_spectrum([-23.5], [2])
    assert axis[values.argmax()] == pytest.approx(-23.5)
    assert values.max() == pytest.approx(4 / (2.5 * np.pi))


def test_missing_mode_intensity():
    with pytest.raises(ValueError, match="one IR intensity"):
        ir_spectrum([10, 20], [1])
