"""The hardware probe reports Apple MPS without pretending it is a CUDA GPU."""

from __future__ import annotations

import torch

from tinyforge import hardware
from tinyforge.warnings import Level


def test_mps_is_probed_and_reported(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    hw = hardware.probe()
    assert hw.mps_available and not hw.cuda_available

    by_code = {item.code: item for item in hardware.diagnose(hw).items}
    assert "HW002" not in by_code  # not the plain "no CUDA GPU" message
    assert by_code["HW009"].level is Level.WARN
    assert "MPS" in by_code["HW009"].message and "CPU" in by_code["HW009"].message


def test_no_mps_keeps_the_cuda_missing_warning(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    hw = hardware.probe()
    assert not hw.mps_available
    assert "HW002" in {item.code for item in hardware.diagnose(hw).items}
