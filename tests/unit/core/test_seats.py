import numpy as np
import pytest

from bgrl.core import seats as S


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_round_trips(n):
    for player in range(n):
        assert S.seat_map(player, n)[0] == player
        for seat in range(n):
            slot = S.to_relative(seat, player, n)
            assert S.to_absolute(slot, player, n) == seat
        arr = np.arange(n) * 10
        rel = S.rotate_to_relative(arr, player)
        assert rel[0] == arr[player]
        assert np.array_equal(S.rotate_to_absolute(rel, player), arr)
        for c in range(n - 1):
            seat = S.seat_cell_to_absolute(c, player, n)
            assert seat != player
            assert S.absolute_to_seat_cell(seat, player, n) == c


def test_rotate_along_axis():
    arr = np.arange(12).reshape(3, 4)       # 4 seats on axis 1
    rel = S.rotate_to_relative(arr, 1, axis=1)
    assert np.array_equal(rel[:, 0], arr[:, 1])


def test_offset_features():
    f = S.offset_features(player=2, n=3, max_seats=5)
    assert f.shape == (5, 2) and f.dtype == np.float32
    assert f[:, 0].tolist() == [1, 1, 1, 0, 0]
    assert f[:, 1].tolist() == pytest.approx([0, .25, .5, .75, 1])


def test_seat_head_mask():
    assert S.seat_head_mask(3, 5).tolist() == [True, True, False, False]
    assert S.seat_head_mask(5, 5).all()


def test_seat_cell_errors():
    with pytest.raises(ValueError):
        S.seat_cell_to_absolute(2, 0, 3)     # only cells 0, 1 live for n=3
    with pytest.raises(ValueError):
        S.absolute_to_seat_cell(1, 1, 3)     # acting player itself
