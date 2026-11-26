from sound_space_visualizer.scenes.hyperspace import JumpDrive, Phase

DT = 1 / 60


def run(drive: JumpDrive, seconds: float, engaged: bool):
    out = None
    for _ in range(round(seconds / DT)):
        out = drive.update(DT, engaged)
    return out


def test_full_jump_cycle():
    d = JumpDrive()
    run(d, 0.5, False)
    assert d.phase == Phase.CRUISE
    out = run(d, 0.6, True)
    assert d.phase == Phase.CHARGE and 0.0 < out.speed_factor < 1.0
    run(d, 0.7, True)
    assert d.phase in (Phase.JUMP, Phase.TUNNEL)
    out = run(d, 1.0, True)
    assert d.phase == Phase.TUNNEL and out.tunnel == 1.0
    out = run(d, 0.1, False)
    assert d.phase == Phase.EXIT and 0.0 < out.tunnel < 1.0
    out = run(d, 1.0, False)
    assert d.phase == Phase.CRUISE and out.speed_factor == 0.0 and out.tunnel == 0.0


def test_charge_speed_rises_monotonically():
    d = JumpDrive()
    speeds = [d.update(DT, True).speed_factor for _ in range(60)]
    assert all(b >= a for a, b in zip(speeds, speeds[1:]))
    assert speeds[-1] < 0.5  # exponential: still slow after ~1 s of 1.2 s


def test_cancel_mid_charge_drains_back_to_cruise():
    d = JumpDrive()
    run(d, 0.8, True)
    progress = d.charge
    run(d, 0.1, False)
    assert d.phase == Phase.CHARGE and d.charge < progress
    run(d, 1.0, False)
    assert d.phase == Phase.CRUISE and d.charge == 0.0


def test_reengage_during_exit_jumps_again():
    d = JumpDrive()
    run(d, 2.0, True)
    run(d, 0.2, False)
    assert d.phase == Phase.EXIT
    run(d, 1.0, True)
    assert d.phase == Phase.CHARGE


def test_flash_peaks_during_jump_only():
    d = JumpDrive()
    flashes = {}
    for _ in range(240):
        out = d.update(DT, True)
        flashes[d.phase] = max(flashes.get(d.phase, 0.0), out.flash)
    assert flashes[Phase.JUMP] > 1.0
    assert flashes.get(Phase.CHARGE, 0.0) == 0.0
    assert flashes[Phase.TUNNEL] == 0.0
