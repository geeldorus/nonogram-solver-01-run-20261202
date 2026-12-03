# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/geeldorus/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/geeldorus/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for the make.fun bounty [Build the best nonogram solver](https://make.fun/bounty/nonogram-solver-01-run-20261202) ([referral](https://make.fun/r/wrkfr1gn)).

Method: belief propagation over row/column run-length factors (exact line
marginals by forward-backward over each clue's automaton), finished by exact
line-solving search that fixes high-confidence cells and branches on the most
uncertain cell of the most constrained line. Puzzles left unsolved get a
portfolio of varied BP regimes (message clamping, temperature, seeded prior
noise, reinforcement). Deterministic: seeded randomness and work budgets, no
clock reads.
