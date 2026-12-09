"""The REAL dashboard stage (bgrl.dash.stage) with a torch-free test job
registered first: `python -m fixtures.stub_dash_stage
--run-dir D --cycle C --jobs echo`. The echo job reads the checkpoint's
meta.json and records the CUDA_VISIBLE_DEVICES it ran under."""

import json
import os
import sys

from bgrl.dash import jobs
from bgrl.dash.stage import main


class EchoJob:
    name = "echo"

    def inputs(self, meta, store=None):
        return jobs.InputsSpec(set_hash="s1",
                               game_source_hash=jobs.game_source_hash(meta.path))

    def run(self, ckpt, inputs, guard):
        meta = json.loads((ckpt.path / "meta.json").read_text(encoding="utf-8"))
        return ({"meta_hash": meta["weights_hash"],
                 "cuda_env": os.environ.get("CUDA_VISIBLE_DEVICES"),
                 "omp": os.environ.get("OMP_NUM_THREADS")}, None)


jobs.JOBS["echo"] = EchoJob()

if __name__ == "__main__":
    sys.exit(main())
