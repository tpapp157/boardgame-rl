"""bgrl.core -- numpy only; importable by actors and games."""

# Public re-exports: `from bgrl.core import StreamSpec, ...`.
from bgrl.core.game import (AuxHook, EmptyGameConfig, GameHooks, GameModule,  # noqa: F401
                            StreamSpec)
from bgrl.core.completion import completable  # noqa: F401
from bgrl.core.policy import (Observation, decode, infoset_policy,  # noqa: F401
                              joint_softmax_np, legal_masks, observe, onehot, sample)
from bgrl.core.mixture import (OtherSource, SeatingDraw, SeatingEntry,  # noqa: F401
                               SpecEntry, draw_seating, draw_spec, resolved_weights,
                               validate_mixture, validate_seating)
from bgrl.core.agents import (ActInfo, Agent, AgentBase, BotAgent,  # noqa: F401
                              ExternalRequest, InferReply, InferRequest, NNAgent,
                              RandomBot, SeatAssignment, bot, make_agent,
                              validate_move)
from bgrl.core.records import (ShardReader, ShardWriter, StepBuffer,  # noqa: F401
                               from_wire, iter_steps, list_shards, make_header,
                               make_record, move_from_json, move_key, move_to_json,
                               read_shard, replay, replay_to, step_view, to_wire)
from bgrl.core.gamelog import GameLog, write_crash_dump  # noqa: F401
from bgrl.core.play import (Multiplexer, commit, decide, draw_setup,  # noqa: F401
                            play_game, run_sync, uniform_forward, uniform_forward_for)
