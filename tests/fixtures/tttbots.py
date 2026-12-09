"""Tic-tac-toe with two DETERMINISTIC bots, to test the duplicate flag:
'bot:first' plays the lowest free cell, 'bot:last' the highest. The game has
no chance and no hidden information, so with no opening plies every game of
one seat arrangement repeats exactly."""

import dataclasses

from fixtures.tictactoe import TICTACTOE


def first(state, rng):
    del rng
    return state.legal_moves()[0]


def last(state, rng):
    del rng
    return state.legal_moves()[-1]


TTT_DET = dataclasses.replace(TICTACTOE, bots={"first": first, "last": last})
