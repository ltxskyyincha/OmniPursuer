# OmniPursuer

OmniPursuer is a learned pursuit policy for multi-exit pursuit-evasion on graphs. A team of pursuers must stop one evader from reaching any exit within 10 steps. One network of about 0.5 million parameters controls teams of 1 to 10 pursuers on graphs with any number of exits.

Against a best-response evader (one that knows the pursuers' policy), OmniPursuer has a higher held rate than Voronoi game pursuit (with 3 free pursuers, the variant that scales to large teams) at every team size from 2 to 10. Pooled over team sizes, it is ahead by 3.4 percentage points for 2 to 5 pursuers and by 1.6 points for 6 to 10. In the 3-pursuer, 5-exit setting of the EPG paper its held rate is 96.4%, against 93.7% for full Voronoi and 63.9% for the EPG network. A decision takes a median of 7 to 13 ms on one CPU thread, almost independent of team size.

This repository contains the inference code, the training code of the final training stage, and the trained weights (`weights/omnipursuer.pt`, SHA-256 `f550fa4333c8d7c2df72f6335d3c25810275056748dbeddee09ba8525ada0725`).

## The game

- The map is an undirected, unweighted, connected graph with maximum degree 8. Some nodes are exits.
- There are k pursuers and one evader. In each step all of them move at the same time: each one stays or moves to a neighbouring node.
- The evader is captured when it ends a step on a pursuer's node, or when it swaps places with a pursuer along an edge. Capture is checked before escape. The evader escapes when it reaches an exit. The pursuers win by capturing the evader or by keeping it away from every exit for 10 steps.
- **Evaluation.** All results below are measured against a best-response evader. It knows the pursuers' policy, including the probabilities of a mixed strategy, and it sees all positions in every step. It does not see which action the pursuers sample in the current step. The *held rate* of an opening is 1 minus the evader's maximum escape probability.

## How OmniPursuer chooses a move

Each step follows a deployment rule (`pursuit_net/policy.py`):

1. **Forced seal.** The rule matches pursuers to the exits the evader can reach in time. If every such exit gets its own pursuer, and that pursuer arrives no later than the evader, the team follows this matching and cannot lose. The check is a bipartite matching and takes about 0.03 ms for any team size.
2. **Blocking plan.** Otherwise the rule searches for a blocking plan: some pursuers walk to guard posts at choke points that cut the evader off from every exit in time, and the others chase the evader. The search budget depends on team size: 3,000 branches for up to 4 pursuers, 1,000 for 5, and no search for 6 or more.
3. **Network, lpa mode** (beam width 8). Used when the rule finds neither a seal nor a plan:
   - Beam search over joint moves, decoded one pursuer at a time, keeps 8 candidate joint moves.
   - A risk table has one row per candidate and one column per evader reply. Capture, timeout and "no exit reachable in the remaining steps" score 0. Escape and certain escape score 1. Every other cell is the value head's estimate that the position after the move is not held. The lost head adjusts it to P(not held) × (0.5 + 0.5 × P(certain escape | not held)), so a position that needs randomisation scores better than one that is lost.
   - If the best candidate's worst case is at most 0.3, the team plays that candidate.
   - Otherwise the team computes the one-step mixed strategy of Voronoi game pursuit. In that strategy only the 3 pursuers nearest to the evader play the matrix game; the others guard their assigned exits or chase the evader. The joint moves in its support join the candidate set and get rows in the risk table. The team solves the table as a matrix game and samples a move from the mixed strategy. The network's candidates are often too similar for useful randomisation, and the Voronoi candidates add the missing variety.

Once the rule finds a seal or a plan, the team locks onto it and cannot lose from that position. The best-response search therefore scores such positions 0. The Voronoi step uses `pursuit_net/hybrid.py` (`FastVoronoiCore`). It produces the same moves as the reference implementation in `pursuit_env/algorithms/voronoi_core.py`, but uses Hall's theorem when many exits have to be assigned, so a 10-pursuer step stays under about 0.1 s.

## Network

`pursuit_net/features.py` and `pursuit_net/model.py`. Width d = 64, about 0.5 million parameters.

| Part | What it does | Why it works for any team size and exit count |
| --- | --- | --- |
| Node features (16) | Steps to the evader and to the nearest and second-nearest pursuer. Number of pursuers that arrive no later, or earlier, than the evader. Whether the node is an exit and whether it can be reached in the remaining steps. Whether it lies in the evader's Voronoi region. Degree, remaining steps, exit margin. | Minima and counts over the pursuers |
| Graph encoder | 5 sparse message-passing layers with mean and max aggregation plus a global mean, computed once per step | Depends only on the graph |
| Set layers | One token for the evader, one for each pursuer (sorted by distance to the evader) and one for each exit reachable in the remaining steps (at most 24). 3 attention layers with pairwise biases from distances, exit margins and whether a pursuer can still guard an exit. | The number of tokens follows the number of pursuers and exits |
| Decoder | Pursuers choose "stay or a neighbour" one after another. Each candidate is scored against every exit: can this pursuer still guard the exit after the move, and has an earlier pursuer already claimed it. The score also uses the pursuer's token and a memory of the earlier choices. | One decoding step per pursuer |
| Value head | Is the position held, and is the position after a joint move held | Means over the token types |
| Lost head | For positions that are not held: certain escape, or needs randomisation | Same |

At inference time, the beam search computes the parts that do not depend on the beam state once per position and runs the beam loop as TorchScript.

## Training method

### Labels from an exact solver

`epg/ceiling.py` solves positions exactly with an AND–OR search. In this search the pursuers commit to a joint move first and the evader replies after seeing it. A position that the pursuers win even under these conditions is **held**: the pursuers have a guaranteed win in the simultaneous game. Every position the search finishes is stored with an exact verdict, and positions left unfinished by a timeout are not stored, so one search proves thousands of positions. `pursuit_net/labels.py` turns them into training targets:

- **Held positions** give the policy label: the first joint move, in the search's order, that keeps the position held. The search tries moves that leave fewer cells to search first, and breaks ties by larger exit margin. This label depends only on the position, so the labels form one deterministic policy that never loses a held position. Joint moves with the same resulting positions and outcomes, such as two pursuers swapping destinations, also count as correct.
- **Positions that are not held** are targets for the value head. A second search, with the evader moving first and a limit of 2 s per position, splits them into "certain escape" and "needs randomisation". These are the targets of the lost head.
- **Forced-seal positions** are handled by the deployment rule. Only a few are kept, as value targets.
- **Positions after a joint move** come from the rows the search tried. A chosen row is held for every evader reply; a rejected row is not held for the reply that refuted it. They are targets for the after-move value.

**Large teams.** With 7 or more pursuers the full solver cannot enumerate the team's joint moves, so label tasks with 6 to 10 pursuers use the *focus solver*. It lets only the 3 pursuers nearest to the evader choose freely, and the others follow the rule above: guard an assigned exit or chase the evader. The rule is one of the team's strategies, so a held verdict and its move are valid for the full team. A not-held verdict only shows that the reduced team fails, and it is used as "not held" for the value head. In the final stage, positions where the focus solver times out (60 s) are solved again with 2 free pursuers, and only the held verdicts are kept.

**Openings.** Label tasks sample openings under the conditions of the EPG paper's Appendix D.2:

- The evader starts 6 to 10 steps from the nearest exit.
- Every exit the evader can reach within 10 steps has a pursuer that is no farther from it than the evader.

Each task searches one of the following:

- the openings only;
- every position reached while the pursuers play Voronoi and the evader moves at random (stages 1 and 2), which includes the positions where Voronoi errs;
- random positions.

**Loss.** The policy loss is the sum, over decoding steps, of the negative log-probability of choosing a correct candidate. The value, after-move value and lost heads use binary cross-entropy. The total loss is policy + 0.5 × (value + after-move + lost).

**Optimisation.** AdamW with weight decay 1e-4 and gradient clipping at 1.0, batch size 256 per GPU, linear warm-up, then cosine decay to 1e-5. The peak learning rate is 1e-3 when training from scratch. When continuing from a checkpoint it is 3e-4 with 100 warm-up steps.

### Training maps

`pursuit_net/maps.py` builds a bank of 5,652 maps. All are connected, have maximum degree 8 and have 30 to 420 nodes. No test map is in the bank.

- 4,000 procedural maps from seven families:
  - grids with holes and diagonal edges;
  - rooms and corridors ("dungeons");
  - random geometric graphs;
  - planar road networks (Gabriel or relative-neighbourhood graphs of a Delaunay triangulation, with random edge removal);
  - perturbed city blocks;
  - sparse graphs (Euclidean minimum spanning tree plus a few short edges);
  - small-world graphs.
- 1,500 "osmlike" maps. Streets are laid out on an area larger than the window, dead ends are added, and the result is cropped to the window, so every cut street leaves a degree-1 stub on the boundary. Most degree-2 nodes are then removed. Real OpenStreetMap street graphs have 18% to 34% degree-1 nodes and only 2% to 17% degree-2 nodes, and none of the seven other families looks like that.
- The 152 dungeon training maps of the EPG repository.

Exits are chosen when a task is created. The five strategies are uniform, biased towards the boundary and dead ends, spread out, clustered, and spread over degree-1 stubs (used for 80% of the tasks on osmlike maps). Team sizes range from 2 to 10. The number of exits is about 1 to 2 times the team size, at most 20.

### Exploit-guided rounds ("mining")

`pursuit_net/mine.py`. After each training round, 2,000 mining tasks do the following:

1. Sample openings on bank maps.
2. Run the best-response evader against the current network. The network plays under the deployment rule with a deterministic choice: greedy decoding in stage 1, the check mode from stage 2 on.
3. For every held opening the evader breaks, follow the escape path to the first position where the network's move turns a held position into a position that is not held.
4. Label that position with the solver.

The mined positions join the training set (repeated 4 times from stage 2 on), and the network trains 10,000 more steps from its current weights. The final stage also mines openings that the solver cannot resolve. For these it walks the escape path to the first position it can prove held, with a 20 s limit per position, and looks for the wrong move from there.

### Training schedule

The released weights come from four successive stages. Each stage starts from the previous stage's last checkpoint and trains on the labels of all earlier stages plus its own.

| Stage | New data | Training | Time |
| --- | --- | --- | ---: |
| 1 | Bank of 4,152 maps (procedural + EPG dungeons). 12,000 label tasks with 2 to 6 pursuers: 1.28 M positions. | From scratch: 30,000 steps, then 4 mining rounds | 3.9 h |
| 2 | 1,500 osmlike maps added to the bank. 12,000 label tasks (55% on osmlike maps, stub exits), with the not-held positions split for the new lost head: 1.05 M positions. | 30,000 steps, then 3 mining rounds in check mode | 3.4 h |
| 3 | 12,000 label tasks with 6 to 10 pursuers, solved by the focus solver: 1.27 M positions | 30,000 steps, then 3 mining rounds with 2 to 10 pursuers | 4.6 h |
| 4 (this repository) | 8,000 label tasks with 6 to 10 pursuers: focus solver, retry with 2 free pursuers. Labels and mining sample maps by family: EPG dungeon training maps 20%, osmlike 25%, procedural dungeons, city, planar and random geometric 10% each, grid, sparse and small-world 5% each. | 15,000 steps, then 4 mining rounds, including openings the solver cannot resolve | 5.0 h |

All stages ran on one server with 8 GPUs (RTX 5090, PyTorch DDP) and 124 CPU worker processes for labelling and mining, about 17 hours in total.

The final stage in detail:

| Phase | Time | Outcome |
| --- | ---: | --- |
| Labels | 31 min | 8,000 tasks, 1.06 M positions: 724 k held, 302 k not held by the reduced team, 32 k forced seals. 2,268 focus-solver timeouts; 2,080 of them solved again with 2 free pursuers, 594 proved held. |
| Round 0 | 43 min | 15,000 steps |
| Rounds 1 to 4 | 19 to 21 min of mining and 28 to 35 min of training per round | The best-response evader broke 9.6%, 9.4%, 8.6% and 8.7% of the held, uncertified training openings. Each round had 673 to 777 openings the solver could not resolve. 63% of those were broken, and 82 to 100 wrong moves per round were found along their escape paths. |

## Results

The results cover three test sets. Every pursuer faces the same best-response evader, and each table only uses the openings that every listed pursuer solved within the search limits (the "same set"). Differences are paired by opening and given as mean ± standard error in percentage points.

Rows labelled lp and check are ablations that use the same weights:

- **lp**: the same matrix game, without the Voronoi candidates.
- **check**: the deterministic choice of the safest beam candidate (beam width 4).

**Voronoi game pursuit** is our team's earlier non-learned algorithm, included in `pursuit_env/algorithms`. It is listed in three variants:

- **full**: checks for a forced seal first, then all pursuers play the matrix game;
- **3 free**: only the 3 pursuers nearest to the evader play the matrix game;
- **2 free**: only the 2 nearest play the matrix game.

**Matching** is the matching heuristic of the EPG paper. **+ certificate** means it uses the same seal and blocking-plan rule as OmniPursuer.

### 2 to 10 pursuers

This test set has 211 to 222 openings per team size. The maps are:

- the 10 × 10 grid and the Scotland Yard board;
- the 20 dungeon test maps of the EPG repository;
- 13 OpenStreetMap city maps: the 7 cities of the EPG paper (Times Square, Eiffel Tower, Big Ben, Sagrada Família, the Bund, Sydney, Hollywood), Hongyadong (Chongqing), Tekes (Xinjiang), Shibuya (Tokyo), the Colosseum (Rome), the Brandenburg Gate (Berlin) and Marina Bay (Singapore).

Openings satisfy the Appendix D.2 conditions. Only openings where the deployment rule finds no certificate are kept: an opening with a certificate is held by every pursuer that uses the certificate, so it does not separate the methods.

| Pursuers / exits | Openings | Same set | **OmniPursuer** | lp | check | Voronoi, 3 free | Voronoi, 2 free | Matching + certificate | OmniPursuer − Voronoi, 3 free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 / 3 | 211 | 211 | **79.7%** | 77.5% | 67.8% | 76.7% | 76.7% | 21.8% | +3.0 ± 1.2 |
| 3 / 5 | 222 | 208 | **86.2%** | 82.8% | 77.4% | 81.7% | 76.1% | 26.9% | +4.5 ± 1.3 |
| 4 / 6 | 222 | 191 | **88.0%** | 84.8% | 81.7% | 85.4% | 78.9% | 28.3% | +2.6 ± 1.4 |
| 5 / 8 | 222 | 185 | **93.0%** | 90.2% | 87.6% | 89.4% | 79.3% | 33.5% | +3.5 ± 1.3 |
| 6 / 10 | 222 | 188 | **96.8%** | 94.7% | 91.0% | 94.5% | 89.9% | 34.6% | +2.3 ± 1.0 |
| 7 / 11 | 222 | 191 | **96.8%** | 93.3% | 92.1% | 95.6% | 89.4% | 34.0% | +1.2 ± 1.0 |
| 8 / 13 | 216 | 186 | **96.5%** | 94.9% | 90.9% | 94.3% | 90.0% | 39.2% | +2.2 ± 1.0 |
| 9 / 14 | 216 | 180 | **97.0%** | 95.5% | 92.8% | 95.9% | 91.9% | 48.9% | +1.1 ± 0.9 |
| 10 / 16 | 216 | 156 | **99.3%** | 98.7% | 95.5% | 98.3% | 97.6% | 43.6% | +1.0 ± 0.7 |

Pooled over team sizes, OmniPursuer − Voronoi (3 free) is +3.4 ± 0.6 points for 2 to 5 pursuers (795 openings) and +1.6 ± 0.4 points for 6 to 10 pursuers (901 openings). With 2 and 3 pursuers, Voronoi with 3 free pursuers is the full Voronoi. Full Voronoi with more pursuers is too slow for this test set (see the timing table below).

### OpenStreetMap city maps

This set uses six city maps: Hongyadong, Tekes, Shibuya, the Colosseum, the Brandenburg Gate and Marina Bay. Each map has 50 openings per configuration under the Appendix D.2 conditions. Openings with a certificate are included.

| Pursuer | 3 pursuers, 5 exits (300 openings) | 5 pursuers, 8 exits (same set 277 of 300) |
| --- | ---: | ---: |
| **OmniPursuer** | **98.9%** | **100.0%** |
| lp | 98.8% | 100.0% |
| Voronoi, full | 98.4% | 100.0% |
| Voronoi, 3 free | (same as full) | 99.6% |
| Voronoi, 2 free | 97.3% | 98.7% |
| EPG network + certificate | 92.3% | 91.7% |
| EPG network + forced seal only | 91.3% | 85.9% |
| Matching | 83.0% | 79.1% |
| EPG network | 76.6% | 40.4% |

OmniPursuer − EPG network + certificate is +6.6 ± 1.2 points (3 pursuers) and +8.3 ± 1.7 points (5 pursuers), and OmniPursuer is not worse on any single opening. For 5 pursuers, the best-response search against full Voronoi and against Voronoi (3 free) exceeded the search limits (600,000 positions or 1,800 s) on 20 and 12 openings, and the same set excludes those openings.

### EPG setting: 3 pursuers, 5 exits

This set has 3,700 openings under the Appendix D.2 conditions:

- 1,000 on the 10 × 10 grid;
- 1,000 on Scotland Yard;
- 50 on each of the 20 dungeon test maps;
- 100 on each of the 7 EPG city maps.

The same set has 3,623 openings.

| Pursuer | Held |
| --- | ---: |
| **OmniPursuer** | **96.4%** |
| lp | 95.5% |
| Voronoi, full | 93.7% |
| EPG network + certificate | 85.0% (84.3 to 85.7) |
| EPG network + forced seal only | 82.2% (81.1 to 82.9) |
| Matching | 66.7% |
| EPG network | 63.9% (61.5 to 67.3) |

OmniPursuer − Voronoi is +2.7 ± 0.2 points. On the 1,312 openings without a certificate, the held rates are 90.0% for OmniPursuer, 87.6% for lp and 82.7% for Voronoi.

**Where the EPG numbers come from.** The EPG authors released weights only for 5 pursuers and 8 exits, and those weights are used for the 5-pursuer columns. For 3 pursuers and 5 exits we trained 7 networks with the EPG method; the table shows their mean and, in brackets, their range. "+ certificate" adds OmniPursuer's seal and blocking-plan rule to the EPG network.

### Time per decision

Median (P90) time in milliseconds for the team's move at the opening, including the certificate check, measured on 20 openings without a certificate per team size, taken from the test maps. The measurement used one CPU thread of a laptop (Intel, family 6 model 189). The Voronoi rows use the same fast core as OmniPursuer.

| Pursuers / exits | 2 / 3 | 3 / 5 | 4 / 6 | 5 / 8 | 6 / 10 | 7 / 11 | 8 / 13 | 9 / 14 | 10 / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OmniPursuer** | 7.0 (13) | 8.9 (18) | 10.5 (39) | 10.7 (38) | 9.8 (12) | 10.2 (14) | 11.0 (16) | 12.3 (15) | 13.0 (17) |
| Voronoi, 3 free | 1.1 (2.3) | 2.1 (8.4) | 2.9 (29) | 2.4 (52) | 4.4 (112) | 5.2 (111) | 4.0 (106) | 21 (219) | 1.7 (195) |
| Voronoi, full | 1.5 (9.2) | 2.5 (13) | 13 (67) | 28 (147) | 72 (430) | 173 (1,079) | est. 3.1 s (2 min) | est. 34.9 s (31 min) | est. 76.8 s (21 min) |

Two of the 7-pursuer openings were refused by full Voronoi because they have more than 200,000 joint moves. For 8 to 10 pursuers, the full-Voronoi row is an estimate from per-row timings multiplied by the number of joint moves, and it does not include solving the matrix game. OmniPursuer's P90 is higher with 4 and 5 pursuers because the blocking-plan search takes longest there; from 6 pursuers on, the rule only checks for a forced seal.

## Usage

Requirements: Python 3.9 or later, numpy, scipy and PyTorch. Inference runs on a CPU.

```bash
pip install -e .
```

Use OmniPursuer as the policy of all pursuers in an environment:

```python
from pursuit_env import GraphMap, PursuitEnv, Role, RuleConfig, cautious_evader
from pursuit_net.policy import NetPursuers

graph = GraphMap.grid(10, 10, exits=[0, 9, 90, 99, 4])      # any connected graph with maximum degree 8
env = PursuitEnv(graph, RuleConfig(max_steps=10), seed=0)
for start in (22, 27, 72):
    env.add_agent(Role.PURSUER, start=start)                  # capture radius 0
env.add_agent(Role.EVADER, start=55)
env.bind_role(Role.PURSUER, NetPursuers("weights/omnipursuer.pt", mode="lpa", width=8))
env.bind_role(Role.EVADER, cautious_evader)
print(env.run().summary())
```

`NetPursuers` is a team policy: bind it to all pursuers. Besides `lpa`, the `mode` argument also accepts `lp`, `check` and `greedy`. Graphs can also be built from an edge list (`GraphMap(n_nodes, edges, exits)`) or loaded from JSON (`GraphMap.load`).

### Training

Training needs the 152 dungeon training maps of the [EPG repository](https://github.com/Cahemgco/EPG_code). That repository has no license file, so it is not included here. Clone it into `epg/upstream/EPG_code`, or set `EPG_CODE_DIR` to its location:

```bash
git clone https://github.com/Cahemgco/EPG_code epg/upstream/EPG_code

python -u -m pursuit_net.run train --out runs/train --init weights/omnipursuer.pt   # continue from the released weights
python -u -m pursuit_net.run train --out runs/train                                   # from scratch
python -u -m pursuit_net.run train --smoke --gpus cpu --out runs/train_smoke          # small run on the CPU
```

`pursuit_net/run.py` runs the final stage of the schedule above: map bank, labels, round 0 and four mining rounds. Training uses `torchrun` on the GPUs given by `--gpus` (default `0,1,2,3,4,5,6,7`), and labelling and mining use `--workers` CPU processes. `--labels` adds label directories from earlier runs to the training set. Running the same command again resumes an interrupted run. The output directory contains the map bank (`maps/`), label shards (`labels/r0`, `labels/mine_r*`), the weights of every round (`train/r*/model.pt`), training logs (`train/r*/train_log.jsonl`) and `run.log`.

Without `--init`, the recipe trains from scratch on the final stage's data only. That data has labels for 6 to 10 pursuers plus mined positions for 2 to 10, so the result is not the released model. The released model also learned from the label sets of stages 1 to 3, which are not part of this repository.

## Repository layout

| Path | Contents |
| --- | --- |
| `weights/omnipursuer.pt` | Trained weights (final stage, round 4) |
| `pursuit_net/` | Network (`features.py`, `model.py`), deployment rule and action selection (`policy.py`, `hybrid.py`), training (`maps.py`, `labels.py`, `labels_codes.py`, `mine.py`, `train.py`, `run.py`) |
| `epg/` | Our tools for the EPG setting: best-response evader (`exploit.py`), exact solver (`ceiling.py`), matching heuristic (`heuristic.py`), loader for the EPG repository's maps (`data.py`). No code from the EPG repository. |
| `pursuit_env/` | The game environment: graphs, rules, engine, built-in policies, Voronoi game pursuit and the certificate wrapper (`algorithms/`) |

Code comments are in Chinese.

## Acknowledgements and license

The setting, the Appendix D.2 opening conditions, the dungeon maps, the matching heuristic and the EPG network baseline come from Lu et al., *Equilibrium Policy Generalization*, NeurIPS 2025 ([arXiv:2511.00811](https://arxiv.org/abs/2511.00811), [code](https://github.com/Cahemgco/EPG_code)). The OpenStreetMap test maps were converted from OpenStreetMap data (© OpenStreetMap contributors, ODbL 1.0) and are not included here.

License: to be decided.
