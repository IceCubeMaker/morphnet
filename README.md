# MorphNet

MorphNet is a tiny evolutionary / genetic-programming system that evolves **string-rewriting networks**. A network maps a problem input string to an output string through a fixed pipeline of splitter, connector, merger, delegator and head elements. Training maintains a population of random networks, scores each one on every problem, keeps exactly one reusable champion model node per problem, and seeds the next generation from those champions via clones, mutants and champion-node injections.

This is an experimental toy system — it is not meant to compete with real sequence-learning methods.

## Install

MorphNet is pure Python (>= 3.10, standard library only, no dependencies).

```bash
nix run github:IceCubeMaker/morphnet            # run without installing
nix profile install github:IceCubeMaker/morphnet # install the `morphnet` command
pip install .                                    # or plain Python, from a checkout
```

Then `morphnet` with no arguments prints usage, and `morphnet demo` runs a smoke test.

## Element semantics

All values inside the network are Python `str`.

| Element | Semantics | Size |
|---|---|---|
| `Node(a, b, c)` | `if a == "" or a in s: return b` else `return c`. `$0` in `b`/`c` is replaced by the whole input `s`. | 1 |
| `Delegator(a, then, else)` | Choose `then` if `a == ""` or `a in s`, otherwise `else`; return chosen.apply(s). | 1 + size(then) + size(else) |
| `Splitter(frac)` | `k = clamp(round(frac * len(s)), 0, len(s))`; return `(s[:k], s[k:])`. | 1 |
| `IOConnector(in_slot, out_slot)` | `in_slot ∈ {"il","ir"}`, `out_slot ∈ {"ol","or"}`. Returns `(pieces[in], pieces[out])` only if both are non-empty. | 1 |
| `Merger(mode, sep, fallback_slot="il")` | Collect output-sides of bonds. If empty, return `pieces[fallback_slot]`. Otherwise combine: `concat_b` → `sep.join(bs)`; `interleave` → round-robin characters then `sep.join`; `take_first` → `bs[0]`; `take_longest` → longest string. | 1 |
| `ModelNode(pid, loops, acc, cost, network, members=())` | A reusable champion sub-network. `apply` runs the stored network's core `max(1, loops)` times. Size is `1 + element_count(network)`, capped at `MAX_NODE_SIZE` so nested nodes still count toward cost. | 1 + min(element_count, 400) |

## Network pipeline

A `Network` contains:

* `split_in` / `split_out` — split the current input `x` and the previous output `y` into `il, ir` and `ol, or`.
* `connectors` — form bonds `(input_piece, output_piece)` wherever both sides are non-empty.
* `merger` — turn bonds into a single intermediate string `s`.
* `delegators` — transform `s` through a chain of conditional routers (may include `ModelNode`s).
* `head` — final conditional transformation producing `out`.

`solve(input, target)` runs for up to `max_iters + 1` iterations:

```
x = input; y = ""; out = ""
for it in 0..max_iters:
    split x → il, ir
    split y → ol, or
    bonds = connector.connect(pieces) for each connector
    s = merger.merge(bonds, pieces)
    out = core_apply(s)      # delegators + head
    if target is not None and out == target: break
    y = out; x = out          # feedback: output re-enters
return out, iterations, cost
```

`cost` counts every element application: splitters, connectors, merger, and `core_size()` (delegators + head, recursively, including nested `ModelNode`s).

## Scoring

* `similarity(out, target)`: `1.0` if equal, otherwise `difflib.SequenceMatcher(None, out, target).ratio()` clamped to `[0,1]`.
* `speed_score(cost, ref=80.0)`: `1.0 / (1.0 + cost / ref)`.
* `compactness_score(elements, ref=60.0)`: `1.0 / (1.0 + elements / ref)`. 1.0 at 0 elements, 0.5 at `ref`.
* `problem_reward(acc, threshold=0.5)`: `acc**2` if `acc >= threshold`, else `0.0`.
* `model_score(result, problem, *, elements, speed_ref=80.0, size_ref=60.0)`: `speed_score(cost) * compactness_score(elements) * similarity(output, target)`.

`elements` is the full `Network.element_count()` of the evaluated model, including all elements inside any nested `ModelNode`s. Fitness reported for a model is the sum of its per-problem `model_score`s. After scoring, `ProblemSet.bump` updates each problem's `best_acc`, `score` and `evals`.

## Champion rule

Each problem stores exactly one reusable `ModelNode` champion:

1. **Closest first**: higher accuracy wins.
2. **Then cheapest**: equal accuracy → lower `cost` wins.
3. **Then smallest**: equal accuracy and cost → lower `element_count()` wins.

Whenever a model is evaluated during training, `ChampionRegistry.consider` immediately replaces the stored champion if the new result is better. The node records how many feedback loops the champion used (`loops`).

## Group champions

In addition to individual problem champions, training keeps one champion per **problem group**. Groups are random subsets of the full problem set, planned once per run from the seed and persisted in `champions.json`. The group champion is the model with the best mean per-problem score across the group, with tie-breaks: higher mean, then lower total cost, then smaller element count. Group champions are serialized as `ModelNode`s with `members` set to the problem ids they cover and `problem_id` set to a stable `grp-<hash>` id.

Group champions join the reuse pool, so `breed_next_gen` clones and mutates them alongside individual champions. This gives the population reusable building blocks that capture partial solutions shared across several problems.

## Adaptive reuse of emergent nodes

Emergent-problem model nodes are sampled more often during training the more they are actually reused by training-data champions. After each generation, every individual and group champion network is walked and any nested `ModelNode` increments a per-problem usage counter. The injection pool then weights base champions uniformly at `1.0` and emergent champions at `min(1.0 + weight * uses, 50.0)`, where `weight` is `cfg.emergent_usage_weight` (default `1.0`) and `uses` accumulates monotonically across generations. The usage map is persisted in `emergent.json` under `"uses"`.

## Evolution loop

1. **Round 0**: create a random population of `cfg.population` networks.
2. Each generation:
   * Evaluate every network on every problem. Champion replacement happens **during** evaluation.
   * Update problem statistics from the already-computed accuracies.
   * Save a checkpoint at the end of the generation (`meta.json` is written last).
   * `breed_next_gen`:
     * up to `population // 8` clones sampled uniformly from the champion pool,
     * up to `population // 4` mutants distributed across the sampled clones, at most `mutants_per_elite` per clone,
     * at least `population // 2` fresh random networks, each with probability `inject_prob` receiving `injections_per_model` calls to `inject_node`.
3. Repeat for `cfg.generations`.

Champion nodes are injected into new networks exactly like random nodes: they may replace `head` or be appended to `delegators`. Injection deep-copies the node so the registry cannot be mutated through a network. To prevent unbounded recursion, champion serialization strips any `ModelNode` nested at depth >= 2, replacing it with an identity `Node(a="", b="$0", c="$0")`. This caps model-node nesting at two levels.

## Config reference

| Key | Default | Meaning |
|---|---|---|
| `population` | 60 | Networks per generation |
| `generations` | 50 | Number of generations |
| `max_iters` | 3 | Iterations of the solve loop |
| `seed` | 1 | RNG seed (deterministic) |
| `inject_prob` | 0.5 | Probability a fresh random net receives injections |
| `injections_per_model` | 2 | Injections per selected fresh network |
| `mutation_rate` | 0.25 | Per-gene mutation probability |
| `mutants_per_elite` | 8 | Mutants generated from each sampled champion |
| `speed_ref` | 80.0 | Reference cost for speed scoring |
| `size_ref` | 60.0 | Reference element count for compactness scoring |
| `speed` | 1.0 | Training speed ratio in [0.02, 1.0]; 1.0 is full speed |
| `group_count` | 20 | Number of problem groups to plan for group champions |
| `group_min_size` | 2 | Minimum problems per group |
| `group_max_size` | 5 | Maximum problems per group |
| `alphabet` | `a-z0-9 ` | Characters used for random strings |
| `out_dir` | `runs` | Default output directory |
| `max_champion_nodes` | 150 | Complexity cap used when injecting champion nodes |
| `emergent_enabled` | True | Enable emergent-problem discovery |
| `emergent_sample_rate` | 0.02 | Fraction of models observed for emergent pairs |
| `emergent_min_acc` | 0.8 | Minimum accuracy to store an emergent champion |
| `emergent_max` | 500 | Maximum number of emergent problems |
| `emergent_max_pairs_per_model` | 20 | Max new emergent pairs per model observation |
| `emergent_usage_weight` | 1.0 | Weight multiplying emergent-node usage counts |
| `sync_repo` | `""` | Git remote URL/path for run mirroring |
| `sync_branch` | `"main"` | Branch used for git sync |
| `sync_every` | 5 | Sync every N generations (0 disables) |

## CLI usage

```bash
python3 -m morphnet demo
python3 -m morphnet train --config examples/config.json --problems examples/problems.jsonl
python3 -m morphnet train --plain --generations 5 --population 30
python3 -m morphnet train --plain --generations 5 --no-resume --champions runs/<run>/champions.json
python3 -m morphnet train --resume runs/<run>
python3 -m morphnet train --resume runs/<run> --force  # override problem set mismatch
python3 -m morphnet eval --model runs/<run>/best.json --problems examples/problems.jsonl
python3 -m morphnet eval --model runs/<run>/best.json --problems examples/problems.jsonl --champions runs/<run>/champions.json
python3 -m morphnet champions --run runs/<run>
python3 -m morphnet champions --file runs/<run>/champions.json
python3 -m morphnet solve --model runs/<run>/best.json --input "hello"
```

`train` launches the curses TUI by default when stdout is a tty; use `--plain` or `--no-tui` for headless output. `--champions PATH` loads champions from `PATH`; when resuming, the run-dir registry wins. `--no-resume` disables auto-load of the run-dir registry. Training can always be resumed to continue improving accuracy — there is no "complete" state. `--force` overrides the problem set mismatch warning when the saved problem set differs from the current one. After training, tables of saved problem champions and group champions are printed.

## Generating problems (API)

Problems can be written by hand as JSONL, or generated from Python code. The `morphnet.generators` module provides helpers and a small base class:

```python
from morphnet.generators import make, from_transform, ProblemGenerator, save_problems

# One-off problems
problems = [
    make("hello", "olleh"),
    make("abc", "cba"),
]

# Apply a function to a list of inputs
problems = from_transform(str.upper, ["ab", "cd", "ef"])

# Custom generator
class ReverseGenerator(ProblemGenerator):
    def generate(self, rng, count=None):
        for s in ["abc", "hello", "test"]:
            yield make(s, s[::-1])

save_problems("problems.jsonl", ReverseGenerator().build(seed=1))
```

Generate from the CLI:

```bash
python3 -m morphnet gen --random 200 --out problems_rand.jsonl --seed 3
python3 -m morphnet gen --module examples/generator_example.py --out problems_gen.jsonl --count 100
python3 -m morphnet train --problems examples/generator_example.py --plain
```

`train --problems` accepts either a `.jsonl` file or a `.py` generator module.

## Problem identity

A problem is identified by its ``id``, not by its input or output string.  The
same input with different outputs (e.g. ``("a","1")`` and ``("a","2")``) and
different inputs with the same output (e.g. ``("x","z")`` and ``("y","z")``)
are all supported and useful.  When a JSONL row has no ``id``, one is
deterministically derived from the ``input + "\0" + output`` pair with a
``p-`` prefix.  If two rows collide on ``id``, the later rows are renamed to
``<id>-2``, ``<id>-3``, … so no problem is dropped.

## TUI keys

| Key | Action |
|---|---|
| `q` | Quit |
| `SPACE` | Pause / resume |
| `s` | Save current population to `runs/<run>/pop-gen<N>.json` |
| `+` / `-` | Raise / lower `max_iters` for subsequent generations |
| `r` | Reset run and restart from generation 0 |
| `[` / `]` | Decrease / increase training speed by `Throttle.STEP` |
| `0` | Set training speed to 100% |
| `9` | Set training speed to 10% |

The TUI requires at least 64×20 characters; otherwise it shows a "terminal too small" message. If curses cannot initialize, the trainer falls back to the plain reporter.

## Files written by a run

Inside `out_dir`:

* `meta.json` — run metadata: `version`, `run`, `generation`, `total_elapsed`, `created`, `updated`, `problem_ids`, `config`
* `config.json` — resolved training config
* `best.json` — JSON array of champion networks
* `problems.json` — JSON array of problem dicts (with `best_acc`, `score`, `evals`)
* `champions.json` — reusable `ModelNode` registry
* `emergent.json` — observed emergent-problem champions and usage counts

## Stopping and resuming

Training can be interrupted with `Ctrl-C` at any time. The trainer writes the current state to the run directory and exits with code `130`. Ctrl-C works in both plain mode and the curses TUI; in the TUI the signal handler sets the stop flag, the current generation finishes, and the final checkpoint is saved.

`--generations N` always means *N more* generations, so resuming a run that ended at generation 3 with `--generations 2` ends at generation 5.

```bash
python3 -m morphnet train --plain --generations 3 --population 30 --out /tmp/mn4
python3 -m morphnet train --plain --generations 2 --population 30 --resume /tmp/mn4
```

`--resume DIR` implies `--out DIR` and loads `meta.json`, `champions.json`, `emergent.json`, and `problems.json` from that directory. If `--config` or `--problems` are omitted, the resolved `config.json` and `problems.json` from the run directory are used. Resuming a run whose `meta.json` has `"done": true` or whose problem set differs from the saved `problem_ids` requires `--force`.

### `meta.json` fields

* `generation` — number of completed generations, i.e. the next generation to run.
* `done` — set to `true` when the run completes normally.
* `interrupted` — set to `true` when the run was stopped by `Ctrl-C`.
* `total_elapsed`, `created`, `updated`, `problem_ids`, `config` — bookkeeping.

You can also commit the run directory to git and resume from a clone.

## Syncing to GitHub

MorphNet can mirror run files to a git repository in the background. First create a repo:

```bash
cd /tmp/mn4
git init
git add -A
git commit -m "initial run"
# create a GitHub repo, e.g. with:
gh repo create myuser/morphnet-runs --private --source=. --remote=origin --push
```

Then train with `--sync-repo`:

```bash
python3 -m morphnet train --sync-repo git@github.com:myuser/morphnet-runs.git --sync-every 5 --out /tmp/mn4
```

Use `--no-sync` to disable sync for a run. One-shot commands are also available:

```bash
python3 -m morphnet sync --run /tmp/mn4 --repo git@github.com:myuser/morphnet-runs.git
python3 -m morphnet pull --repo git@github.com:myuser/morphnet-runs.git --run mn4 --out /tmp/mn4-copy
python3 -m morphnet train --resume /tmp/mn4-copy
```

Credentials are not handled by MorphNet; sync relies on your existing git/SSH/`gh` authentication. Sync failures are logged as warnings and never stop training.

## File map

| Module | Purpose |
|---|---|
| `morphnet/elements.py` | Core elements plus `ModelNode` |
| `morphnet/model.py` | `Network`, `SolveResult`, `core_apply`, `core_size` |
| `morphnet/scoring.py` | `model_score = speed × compactness × accuracy` |
| `morphnet/evolve.py` | `Config`, random generation, mutation, evaluation |
| `morphnet/breeding.py` | `breed_next_gen`, `inject_node` |
| `morphnet/registry.py` | `ChampionRegistry`, `make_model_node`, group planning |
| `morphnet/engine.py` | `Trainer`, evolution loop |
| `morphnet/stats.py` | `GenStats`, `RunResult` |
| `morphnet/generation.py` | Per-generation evaluation |
| `morphnet/throttle.py` | Training speed throttle |
| `morphnet/emergent.py` | Emergent-problem registry |
| `morphnet/store.py` | JSON persistence |
| `morphnet/cli.py` | Command-line parser/entry point |
| `morphnet/cli_commands.py` | Barrel re-exporting command modules |
| `morphnet/cli_train.py` | `train` / `resume` command |
| `morphnet/cli_gen.py` | `gen` command |
| `morphnet/cli_inspect.py` | `demo`, `eval`, `champions`, `emergent`, `solve` commands |
| `morphnet/cli_git.py` | `sync`, `pull` commands |
| `morphnet/plain.py` | Plain-text progress reporter |
| `morphnet/tui.py` | Curses dashboard |

## Design notes / interpretation choices

* **`$0` substitution**: only the chosen branch (`b` or `c`) is evaluated; `$0` is replaced by the whole input string `s` before returning.
* **Merger fallback**: on iteration 0 the output side `y` is empty, so bonds are usually empty. The merger falls back to `pieces[fallback_slot]` (default `"il"`) so the network still has a signal to work with.
* **Immediate champion replacement**: champions are updated during evaluation, not at generation end, so the registry always reflects the best model seen so far.
* **Model-node nesting cap**: champion serialization strips nested `ModelNode`s at depth >= 2, preventing unbounded recursion and runaway cost.
* **Element count cap**: mutation and injection keep the total near `cfg.max_champion_nodes` to keep evaluation cheap. Model-node size uses the full nested `element_count()` capped at `MAX_NODE_SIZE` so compactness scoring reflects nested structure.
* **Group champions**: groups are sampled once per run from the RNG seed and stored in the registry, so resumed runs keep the same groups.
* **Determinism**: every random decision uses a `random.Random(seed)` instance; no global `random` state is touched.
* **No external dependencies**: the whole project uses only the Python standard library.

## Tests

```bash
python3 -m unittest discover -s tests -v
```
