# gatedtrain

gatedtrain checks whether a newly trained model checkpoint is really better than (or, if you choose, no worse than) the model it started from. It
calls the new checkpoint better only when it beats a criterion you registered before training, on held-out test
data the trainer never saw. It also records what went into each training run, so that you can later ask which
checkpoints may have used a given piece of training data, for example after finding a problem in it.

It is for people who fine-tune models and want a decision they can defend, made by rules that were fixed before
the results came in. It works with external trainers and evaluators.

This is a prototype. Reports and records of the demo and of external runs carry the tags `prototype` and
`unpromotable`, which mark them as not fit for promoting a model. AI-native projects are a preview.

## How it works

You fix the test before training. You train while a ledger records which data was read, then score the old and the
new model on held-out test data, and a gate gives one of four results in a report.

```mermaid
flowchart LR
    data["Your data"] --> train_part["Training data"]
    data --> sealed["Sealed test set (held back)"]
    reg["Criterion registered before training"] --> gate
    base["Base model"] --> cand["Train a candidate"]
    train_part --> cand
    cand --> ledger["Consumption ledger (what training read)"]
    cand --> eval["Score base and candidate on the sealed set"]
    base --> eval
    sealed --> eval
    eval --> gate{"Gate"}
    gate --> result["PASS / FAIL / INCONCLUSIVE / MISSING"]
    result --> report["Gate report"]
```

- The **registration** fixes the criterion before training: the metric, the margin to beat and how sure the test
  must be. The spec records the registration file's SHA-256 hash; `validate` and `run` refuse if the file no longer
  matches.
- The **sealed test set** is the evaluation data, kept apart from the training data. How strictly this is enforced
  depends on how you use gatedtrain; see
  [Concepts](https://github.com/gatedtrain/gatedtrain/blob/main/docs/concepts.md#sealed-test-set).
- The **gate** compares the two models item by item. Only PASS means the candidate met the registered rule.
- The **consumption ledger** records which training data each run read, so the `impact` command can trace data to
  checkpoints.

Each idea is explained in [Concepts](https://github.com/gatedtrain/gatedtrain/blob/main/docs/concepts.md).

## Install

gatedtrain is on PyPI. It needs **Python 3.12 or 3.13**: a newer Python (3.14 or later) finds no release, and pip
prints `No matching distribution found for gatedtrain`. Check yours with `python3 --version`, and install into a
virtual environment, not into the system Python.

```sh
python3.12 -m venv .venv                      # or python3.13
. .venv/bin/activate
python -m pip install gatedtrain
gatedtrain --version                          # prints the installed version
gatedtrain setup check                        # reads the machine, changes nothing: what AI-native projects still need
```

**Stock Ubuntu or Debian: `python3.12 -m venv` fails.** The command prints `The virtual environment was not created
successfully because ensurepip is not available` and names a package to install. That package is the one thing in this
README that needs an administrator:

```sh
sudo apt install python3.12-venv              # ask an administrator if you have no sudo
rm -rf .venv                                  # the failed attempt left a broken .venv behind
python3.12 -m venv .venv
```

Do not work around it with `pip install` outside a virtual environment: on these systems pip refuses with
`externally-managed-environment`, by design.

**No administrator, or no Python 3.12 or 3.13: use [uv](https://docs.astral.sh/uv/).** Install uv from its own
instructions (it needs no root); it downloads a suitable Python by itself. `uv venv` makes an environment with no
`pip` in it, so install with `uv pip`: a bare `pip` there is the system's pip and is refused.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install gatedtrain
```

The demo below also needs PyTorch: install `gatedtrain[tier-a]` instead of `gatedtrain`.

AI-native projects use two more packages, `gatedtrain-agent` and a scenario pack such as `gatedtrain-pack-text-task`.
They are **not on PyPI**: each is installed from its git tag, and its README gives the exact line. Install them into
the same environment. The agent has no `--version`; read its version with `python -m pip show gatedtrain-agent`. The
whole path, in order, from the model download to the report, is in the
[quickstart without sudo](https://github.com/gatedtrain/gatedtrain/blob/main/docs/sudo-free-quickstart.md#the-order-of-the-steps).

## Try it

The demo trains a very small model on two-digit addition, on a CPU. It needs a checkout of this repository, because
the demo files are not in the PyPI package. From a checkout, in the environment of the previous section:

```sh
python -m pip install -e '.[tier-a]'          # the tier-a extra installs PyTorch
gatedtrain validate demo/spec.yaml            # checks the spec and its registration; prints "ok"
```

Then run it from the repository root, with a fresh `demo/baseline` path:

```sh
gatedtrain warmup demo/warmup.yaml --out demo/baseline    # trains the starting (base) model
gatedtrain run demo/spec.yaml --runs-root demo/runs       # trains a candidate, scores both, prints the gate report
gatedtrain impact demo/data/train/shard-00003.jsonl --runs-root demo/runs   # which checkpoints may have used this shard
```

`run` prints its output directory and the gate report. The
[CPU quickstart](https://github.com/gatedtrain/gatedtrain/blob/main/docs/quickstart.md) explains each line of the
report and shows control runs that FAIL or come out INCONCLUSIVE on purpose.

## No sudo

The AI-native keeper runs without sudo by default: `gatedtrain setup keeper` prints user-level commands for a keeper
under your own OS user (same-user mode), and `gatedtrain setup check` names the outside prerequisites and changes nothing: gatedtrain itself needs no sudo, but rootless
Docker and its prerequisites (uidmap, subuid ranges, the NVIDIA CDI spec) may need an administrator once on a machine that lacks them. Same-user mode follows the procedure but does not seal the data from your account, and
every result says so on its first line:

```text
keeper mode: same-user (NOT sealed from the user's account: the procedure is followed, the sealed data is not protected from anything running as the user; to harden: gatedtrain setup keeper --mode separate-user)
```

To harden, run the keeper under its own OS user (`gatedtrain setup keeper --mode separate-user`, one sudo). See the
[quickstart without sudo](https://github.com/gatedtrain/gatedtrain/blob/main/docs/sudo-free-quickstart.md) and
[Keeper modes](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md#keeper-modes).

## Three ways to use it

| Way | What it is | Read |
|---|---|---|
| The CPU demo | A small model on two-digit addition, trained and gated on a laptop. The quickest way to see a gate report. | [Quickstart](https://github.com/gatedtrain/gatedtrain/blob/main/docs/quickstart.md) |
| External training runs | You train with your own framework (for example TRL or NeMo RL) on your GPU. A recipe repository's adapter reads the run's outputs, and `ext-collect` gates them. gatedtrain does not start the training itself. | [External runs](https://github.com/gatedtrain/gatedtrain/blob/main/docs/external-runs.md) |
| AI-native projects (preview) | `gatedtrain project` runs one goal through fixed stages and seals part of your data for the test itself. On Linux, a keeper (a service) signs every record. By default it runs under your own OS user: it follows the procedure, but nothing is sealed from your account. Under its own OS user (hardened) it also holds the sealed data out of your account's reach. | [AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md) |

## Campaigns (preview)

A campaign lets an agent improve a model over several rounds against sealed test data, with a keeper that counts every
look at that data. One campaign seals three kinds of set from your labelled data: **S**, which gates each round's
candidate, **C**, which is tested once, at the close, on the final model, and **R**, one or more regression sets that
the final model must not fall below by more than a stated margin. Each round is an ordinary project that the campaign
enrols; a round is accepted only if it passes S against the current best model and the R check holds against the start
model. The agent never sees a score, an effect or an interval. It does see whether each round was accepted, the alpha
numbers of the round's signed result, the alpha wealth of S and C, whether the regression sets can still fund a round,
and the GPU hours used; from these it can tell whether a round failed on S or passed S and failed on R.

The person takes these steps (every `campaign` command takes the campaign directory, `root`):

```sh
gatedtrain campaign create ROOT --keeper SOCKET --data target.jsonl --scorer NAME --start-model DIR \
    --regression-data other.jsonl --regression-name math     # seals S, C and R and shows what to confirm
gatedtrain campaign add-regression ROOT --regression-data more.jsonl --regression-name code   # before confirm
gatedtrain campaign confirm ROOT                             # you read the sentence and type yes
gatedtrain campaign approve ROOT                             # per-round approval: shows this round's GPU estimate
gatedtrain campaign round-open ROOT --project ROUND_PROJECT  # the round project lives under ROOT
gatedtrain campaign account-gpu ROOT --round N --seconds S   # correct a round's driver GPU seconds (not checked)
gatedtrain campaign status ROOT                              # state, rounds, caps and GPU hours, never a score
gatedtrain campaign close ROOT                               # the one test on C, then the signed report
gatedtrain campaign report ROOT                              # print the closed campaign's signed report
gatedtrain campaign verify ROOT --keeper SOCKET              # or --fingerprint FP; --accept-mode same-user
```

- **Caps and defaults.** `--max-rounds 3` (at most 8) and `--max-consecutive-fails 2`: the campaign stops being open to
  new rounds after that many rounds in a row that were not accepted. `--round-margin 0` (the gain a round must show on
  S, more than this), `--closing-margin 0` (the gain the final model must show on C, more than this: by default any
  gain), `--regression-margin 0.05` (the largest drop that still counts as held), `--round-mde 0.05` (the gain the sets
  are sized for). The GPU budget defaults to (rounds x 0.8 + 0.5) x 1.25 hours, fixed when you confirm, and a round's
  and the closing test's estimates default to the budget's share at 0.8 and 0.5. These are the keeper's planning
  anchors, which know no scenario pack: the text pack needed about twice as much in a greedy test campaign on a real GPU
  (1.77 GPU hours per round, 0.82 for the closing test); take `--gpu-hours`, `--round-gpu-hours` and
  `--closing-gpu-hours` from your scenario pack's README for the decoding you use. `campaign create` prints the
  estimates it used and whether they were given or are the default split. `--no-regression-guard` waives the regression
  check and every report says so first. A target file needs about 6,380 distinct rows to see a 0.05 gain, and each
  regression set is a separate file of at least 3,190 distinct rows at the default margin; with less,
  `--accept-inconclusive` plans the sets for the largest gain the rows support and says so.
- **What you confirm.** `campaign confirm` shows one sentence built from what the keeper will sign (never from a file
  in the campaign directory): the data hashes and sealed sizes, the scorer and its direction, the margins, the caps,
  the GPU budget, the start model's file hashes, each regression set and the decoding mode. Pass the round decoding
  your scenario pack documents with `campaign create --deployment FILE` (`{sampler, eval_seeds}`): the sentence then
  names sampled or greedy decoding, the temperature and the samples per item, and every round must use it; without it
  the sentence says "decoding mode not pinned until round 1". The keeper refuses a sentence that leaves one out.
- **Per-round approval.** Every round needs your own `campaign approve`, which shows the round's cost, the hours used
  (driver-reported and the keeper's own) and the hours left, and prints the sentence it records, also with `--yes`;
  one approval serves one round. The keeper takes it only from your OS user, which an agent running as you
  shares: approval is cooperative, and no MCP tool wraps it.
- **Round projects.** A round project runs its pipeline as usual; `project plan ROUND_PROJECT intake_seal` shows the
  campaign's sets (S, C, the regression sets and the rows released for training). Its `preregister` decision must
  say `"metric_confirmed": true` (that you saw the plan sentence); the round registers under the campaign's
  confirmation, so no `keeper confirm` is needed in it.
- **Closing.** `campaign close` runs the closing tests on the model records the keeper kept when the rounds were
  evaluated (`--final` and `--baseline` are optional and only checked). It checks and copies both models before the
  campaign turns `closing`, so a refused close leaves the campaign open. If the closing test can never run (the final
  model's files are gone, the pack was removed), you can close with `--skip-closing-test`: the headline is then
  `closing_test_not_run`, never a PASS. `--abandon-pending` closes past a round whose regression check cannot
  complete. Both are your waivers: like `confirm` and `approve`, each asks you to type `yes` (or pass `--yes`), and
  `--json` without `--yes` refuses.
- **What it guarantees.** The sealed sets are held and scored by the keeper. A round set is scored only for the
  projects the campaign enrolled, C only once, R only by the campaign's own operations and within the caps you
  confirmed. The agent cannot change the caps, the scorer or the margins after your confirmation through the keeper.
  The closing report is signed, lists every attempt on S, C and R, and `campaign verify` replays the alpha ledgers and
  checks the chain of models, the caps and the counts. With a keeper under another OS user (separate-user mode) and
  no rootful Docker access, the guarantee is the one in [AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md#guarantee).
  With a keeper under your own OS user (same-user mode, the default), the procedure is followed but the sealed sets
  and the signing key are not protected from anything running as your user. Every `campaign` command prints the
  keeper mode it observed, the signed report states it (`keeper_mode`; a same-user headline carries "same-user
  keeper: procedure followed; sealed data not protected from the user's account"), `campaign verify` exits 1 on a
  same-user result unless you pass `--accept-mode same-user`, and `campaign create --require-keeper-mode
  separate-user` refuses a same-user keeper.
- **Limits, stated honestly.**
  - Resolution falls with the data. With 600 sealed rows per set (a target file of about 2,400 rows, which the keeper
    takes only with `--accept-inconclusive` or a larger `--round-mde`) the smallest gain that can be seen is about
    0.08 (0.0815), not 0.05; the keeper takes still fewer rows with `--accept-inconclusive`, and the gain they can show
    grows further. Tests on such sets most likely end INCONCLUSIVE.
  - A candidate whose answers on R equal the start model's exactly gets a zero-width interval, which is INCONCLUSIVE,
    and counts as not held; its test also costs R's alpha wealth.
  - Approvals and confirmations are cooperative: they are only as strong as your OS account. The driver's GPU hours are
    driver-reported: a round project's `report` stage sends the seconds its backend recorded for its jobs, and
    `gatedtrain campaign account-gpu ROOT --round N --seconds S` corrects a round's running total (the keeper adds the
    hours it saw itself and does not check the driver's). `campaign status` and the report show both parts and their sum
    against the budget; `status` and `approve` name each round whose driver hours were not reported. The per-round
    project cap (1.5 times the estimate) and the backend budget setting are the driver's job and are not wired yet: the
    driver does not yet set a per-round GPU budget on the round project, and the keeper's reserve rule uses
    driver-reported hours. A refused report of the driver's seconds is only a warning, so these are cooperative numbers.
    The hours the agent sees include the keeper's own, which grow when it tests the regression sets, so they also show
    that a round passed S.
  - `verify` run offline cannot detect a deleted round result and binds a round result to its round by number and alpha
    numbers only (`OFFLINE_ROUND_LIMIT`); `--keeper` closes both. Attempts exist only in the signed report.
  - Every campaign test arm runs under the generator time limit the scenario pack declares (1,200 s per arm when it
    declares none). In a greedy test campaign on a real GPU an arm of a regression set's closing test was killed at
    1,211 s: a trained model ran 1.4 to 1.8 times slower than its base model, and a root job was also running on the
    same GPU (when it started and how much it slowed the arm were not measured), so plan the sets and the decoding for
    the trained model's speed and a GPU that other jobs may share. A pack may declare a longer limit only when it fits
    the keeper's wait for an evaluation: at most (3,300 s - GPU wait) / 2 per arm, which is 1,200 s with the default 900
    s GPU wait and grows when the owner lowers `--gpu-wait-s` (0.7.1).
  - The separate-user guarantees of campaigns were tested only in process (an owner uid other than the test user's) or
    with injected kernel answers, never with a real second OS user and keeper; check them by hand on a host with a real
    keeper user before relying on them.
  - A crash during a round's sealed test leaves an open attempt; the next `campaign approve` or `round-open` settles
    it (not passed unless its scores were stored), so the next round does not wait for the crashed round's `report`.
  - The first granted round pins the sampler, the evaluation seeds and the samples per item for every later round;
    the other statistical fields of a round's registration (alpha, interval, planning effect, bootstrap) are checked
    per registration only and may differ between rounds. Your confirmation sentence names the decoding mode (sampled
    or greedy) only when the campaign was created with `--deployment`; the closing report always states it and what
    the scores estimate: under sampled decoding the expected score under the registered sampler, not guaranteed to be
    bitwise reproducible across runs (one repeated sampled evaluation in a second container differed; the text pack's
    numbers are in [Campaigns](docs/ai-native.md#campaigns)), with the baseline's draw reused across rounds, and not
    comparable with a greedy score.
  - A campaign is not a proof that the model improved for any purpose beyond C and R. The false-pass rate of an agent
    that hill-climbs on noise was simulated, not proved for every agent: the tests assert that it stays within 0.05
    plus three standard errors (0 of 200 campaigns with no true gain ended in PASS), that the closing test alone holds
    that bound when every round is accepted (5 of 400 campaigns), and that a broken procedure exceeds it (a negative
    control).

See [AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md#campaigns) for the
details.

## Learn more

The guides below are also published as a website: <https://gatedtrain.github.io/gatedtrain/>.

- [Concepts](https://github.com/gatedtrain/gatedtrain/blob/main/docs/concepts.md): registration, sealed test set,
  gate results, alpha spending, the consumption ledger and `impact`
- [Commands](https://github.com/gatedtrain/gatedtrain/blob/main/docs/commands.md): every subcommand
- [External runs](https://github.com/gatedtrain/gatedtrain/blob/main/docs/external-runs.md): adapter plugins and
  recipe repositories
- [AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md): the keeper and its two
  modes, rootless containers and scenario packs, with their guarantees and limits
- [Quickstart without sudo](https://github.com/gatedtrain/gatedtrain/blob/main/docs/sudo-free-quickstart.md): the
  prerequisites, `setup check`, the same-user keeper and how to harden it
- [NeMo RL on a rootless host](https://github.com/gatedtrain/gatedtrain/blob/main/docs/rootless-nemo-rl.md): lessons
  from the first runs
- [Configuration](https://github.com/gatedtrain/gatedtrain/blob/main/docs/configuration.md): the host file and
  environment variables
- [Development](https://github.com/gatedtrain/gatedtrain/blob/main/docs/development.md): tests and design references
- [Tier B runbook](https://github.com/gatedtrain/gatedtrain/blob/main/docs/tier-b-runbook.md): a GPU run with NeMo RL
- [Changelog](https://github.com/gatedtrain/gatedtrain/blob/main/CHANGELOG.md)

## Data and licenses

- GSM8K (`openai/gsm8k`, MIT, © 2021 OpenAI): downloaded by `export-gsm8k` at a pinned dataset commit. The fixtures
  under `tests/fixtures/tierb/` are synthetic rows in GSM8K's shape; `tests/fixtures/r11/longrun/raw_samples.json`
  quotes one GSM8K test question (see `THIRD_PARTY_NOTICES.md`).
- NeMo RL and NeMo Evaluator (Apache-2.0): used unchanged as external tools at pinned commits (NeMo RL `4f39fd8`,
  NeMo Evaluator `ea35ba3`); the NeMo RL container image is built from NeMo RL's own Dockerfile
  (`containers/nemo-rl-uid1000/README.md`). gatedtrain quotes NeMo Evaluator's GSM8K prompt text so that training
  and evaluation prompts agree (see `THIRD_PARTY_NOTICES.md`).
- Qwen3-0.6B (Apache-2.0, Qwen team): the base model of the Tier B run; downloaded by the operator, not
  redistributed (a few of its responses are quoted in `raw_samples.json`).
- Checkpoints: the external-run commands hash model files and read safetensors headers and JSON; they never unpickle
  a checkpoint. The Tier A stand-in model loads its own checkpoint with `torch.load(..., weights_only=True)`; load
  only checkpoints you produced.

## License

gatedtrain is licensed under the Apache License, Version 2.0 (`LICENSE`). See `NOTICE` for the copyright notice and
`THIRD_PARTY_NOTICES.md` for the third-party material it includes.

Names of third-party projects and products are trademarks of their owners; gatedtrain is not affiliated with or
endorsed by them.
