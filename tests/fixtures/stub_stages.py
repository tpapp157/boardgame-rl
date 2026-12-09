"""Stage stubs for the run-driver tests: torch-free stand-ins for
bgrl.runtime.selfplay / train, run as `python -m fixtures.stub_stages
<stage> --run-dir D --round R --cycle C` through tiny wrapper modules.

selfplay: writes a finished, empty shard for --round (header from the run's
state + config) and its summary JSON. train: writes nothing. Each exits
with $BGRL_STUB_<STAGE>_EXIT (default 0) and prints whether torch was
imported.
"""

import argparse
import os
import sys
from pathlib import Path


def main(stage, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--cycle", type=int, default=None)
    a = ap.parse_args(argv)
    code = int(os.environ.get(f"BGRL_STUB_{stage.upper()}_EXIT", "0"))
    print(f"stub {stage}: round {a.round} cycle {a.cycle} exit {code}", flush=True)
    if code == 0 and stage == "selfplay":
        from bgrl.core.game import load_game
        from bgrl.core.io import atomic_write_json
        from bgrl.core.records import ShardWriter, make_header
        from bgrl.runtime.config import hashes, load_run_config
        from bgrl.runtime.rundir import RunDir
        p = Path(a.run_dir)
        rd = RunDir(p.name, p.parent)
        st = rd.read_state()
        gm = load_game(st.game)
        dh, fh = hashes(load_run_config(rd.config_json), gm)
        h = make_header(game=st.game, encoder_version=gm.encoder.encoder_version,
                        schema_hash=st.schema_hash, data_hash=dh, full_hash=fh,
                        config_segment=st.config_segment, generator=f"{rd.run_id}/0",
                        run_id=rd.run_id, round=a.round, streams=gm.streams, phases=gm.phases)
        ShardWriter(rd.shard_path(a.round), h).close()
        atomic_write_json(rd.summary_path(a.round), {"games": 0, "rows_usable": 0,
                                                     "resolved_frac": None})
    print(f"stub {stage}: torch={'torch' in sys.modules}", flush=True)
    return code
