"""bgrl.testing.bench -- the algorithm bench.

treewalk      explicit game tree, expected returns, best responses (numpy only)
nashconv      NashConv of a tabular or model policy (torch only lazily)
perf          per-game decision-budget breakdown (torch only lazily)
compositions  named learner compositions + per-game bench base (torch-free)
run           one (game, composition, seed, budget) cell -> NashConv curve;
              IQM / bootstrap-CI aggregation (torch only lazily)
gate          regression gate vs bench_baseline.json
cli           the `bgrl-bench` console script (run / grid / table / gate / perf)
"""
