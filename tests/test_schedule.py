from exactload.schedule import Schedule


def _ids(n=37):
    return [f"w{i:03d}" for i in range(n)]


def test_schedule_identical_across_constructions():
    a = Schedule(_ids(), 17, 25)
    b = Schedule(_ids(), 17, 25)
    assert a.digest() == b.digest()
    for u in range(25):
        assert a.update(u) == b.update(u)


def test_schedule_structure():
    s = Schedule(_ids(37), 17, 9)  # 37 windows -> 4 updates per epoch
    assert s.updates_per_epoch == 4
    for u in range(9):
        up = s.update(u)
        assert len(up) == 8
        assert [x.lesion for x in up] == [True] * 4 + [False] * 4
        assert all(x.epoch == u // 4 for x in up)
    # within an epoch every window is used at most once
    used = [x.window_index for u in range(4) for x in s.update(u)]
    assert len(set(used)) == len(used) == 32


def test_schedule_depends_on_seed():
    assert Schedule(_ids(), 17, 10).digest() != Schedule(_ids(), 18, 10).digest()


def test_schedule_prefix_stable():
    """Updates do not depend on the total requested length."""
    a = Schedule(_ids(), 17, 6)
    b = Schedule(_ids(), 17, 30)
    for u in range(6):
        assert a.update(u) == b.update(u)
