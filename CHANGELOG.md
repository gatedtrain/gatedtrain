# Changelog

Release notes, newest first. Each release lists what is new and what changes for users of the earlier release. The
"Rules" line at the end of a release names the rules behind the changes; the [test reference](tests/README.md) maps
each rule to its tests.

## Changes in 0.8.0

Campaigns for the AI-native path (design revision 28, published with this release; see
[Campaigns](docs/ai-native.md#campaigns)). The analysis code version stays `gatedtrain 0.3.0`: `gates.py` and the
statistics did not change. Scenario packs and the agent that use campaigns pin `gatedtrain>=0.8,<0.9`; a keeper older
than 0.8.0 does not serve the campaign ops.

New:

- `gatedtrain campaign create | add-regression | confirm | approve | round-open | abandon | status | account-gpu |
  close | report | verify`: several rounds of improving one model against sealed sets that the keeper holds (S for
  the rounds, C once at the close, R regression sets), with per-round approval, signed caps, a signed closing report
  and a verifier.
- Keeper ops `campaign_open`, `campaign_add_regression`, `campaign_confirmation_plan`, `campaign_confirm`,
  `campaign_round_plan`, `campaign_approve_round`, `campaign_round_open`, `campaign_round_abandon`,
  `campaign_check_regression`, `campaign_account_gpu`, `campaign_close`, `campaign_status`, `campaign_records`, and the
  signed `campaign_report`.
- Keeper op `campaign_round_base`, addressed by an enrolled round project (not by the campaign), and
  `KeeperTrust.chain_head()`: the file names and sha256 the round's baseline must list (round 1: the start files;
  later: the last accepted round's candidate), refused (AN-35) for a project that is not enrolled or a round that is
  no longer planned. A pipeline stage that only knows its project gets the chain head without a path from the agent;
  the client checks it against the project's own signed `round_open` record (AN-14 on a mismatch), and the
  in-process trust backend refuses it.
- `campaign create` notes the absolute path of `--start-model DIR` in the campaign's `setup.json`
  (`CampaignTrust.start_model_dir()`, None for an older root): a hint where the start model's bytes are, never a
  trust anchor; a stage that reads them checks each file's sha256 against the keeper's chain head.
- The confirmation sentence names, and the keeper requires, the data hashes and sealed sizes, the claim's scorer and
  direction, both margins, the caps, the GPU budget and every start file's sha256; the CLI builds it from
  `campaign_confirmation_plan`, never from the driver's `setup.json`.
- `campaign create --deployment FILE` (keeper `campaign_open` `deployment`): the round decoding `{sampler, eval_seeds}`
  as the scenario pack documents it (a pack's deployment record is taken as written), checked with the registration's
  own sampler and seed rules (the campaign rule id on a bad one, before anything is stored) and pinned from the start.
  The confirmation then names the decoding mode, the temperature and the samples per item in the words of the sampled
  campaign design (for example "every model answers with sampled decoding (temperature 0.7, top_p 1, at most 1,024
  new tokens, 4 samples per item under seeds 11, 12, 13, 14); ..."), the keeper requires those phrases, and every
  round, round 1 too, must register that deployment (AN-8). Without `--deployment` the sentence says "decoding mode
  not pinned until round 1", and the first granted round pins the sampler, the evaluation seeds and the samples per
  item for every later round, as before. gatedtrain itself knows no pack's sampler: the file comes from the pack.
  The sampler numbers are shown exactly (the shortest text that reads back as the same number, so 0.7 and 1 as in
  the design, never rounded to six digits); a temperature, top_p or max_new_tokens that is not finite (JSON `1e400`
  or `Infinity`) is refused (REG-FIELD, under the campaign rule id) by the CLI and by the keeper before anything is
  stored. A pack deployment record must be at `schema_version` 1; a file above 64 KiB is refused unread.
- An enrolled round project's `report` stage sends the round's driver GPU seconds (the sum its backend recorded for
  its jobs, `KeeperTrust.account_round_gpu`) to `campaign_account_gpu` as the round's running total before it asks
  for the round result, so the keeper's GPU reserve sees them (the G3 dry run reported them by hand); a refusal is a
  warning on stderr, never a blocked round result. `gatedtrain campaign account-gpu ROOT --round N --seconds S` is
  the person's correction, labelled driver-reported. `campaign status` (text and a `gpu` block in `--json`) and the
  report text show the driver-reported and the keeper's own hours, labelled, and their sum against the budget (the
  report text used to show the keeper's hours alone against the whole budget). A round whose driver GPU hours never
  reached the keeper (the report stage could not send them, or the round stopped before it) counts 0 and is listed:
  `campaign_round_plan` `driver_gpu_not_reported` (round numbers), `campaign status` `gpu.driver_not_reported` and
  the line "round N: driver GPU hours not reported" in `status` and `approve`, so an under-reported budget shows. A
  first total of 0 seconds is recorded as reported.
- Keeper op `campaign_round_sizes`, addressed by an enrolled round project, and `KeeperTrust.round_sizes()`: the
  campaign's set sizes (S, C, each R set, the released rows; counts only, as confirmed). An enrolled round project's
  `intake_seal` plan shows them instead of the generic split of an ordinary project, which the G3 dry run showed
  ("399 will be sealed") while the run used the campaign's sets. Only a project whose receipts hold its signed
  `round_open` asks the keeper; `campaign round-open --project` now syncs that record into the project's receipts.
- `campaign approve` shows the sentence it records once: in the prompt, or printed with `--yes`; and the GPU hours
  used, driver-reported and the keeper's own.
- `campaign create` prints the GPU estimates it used and whether they were given or are the keeper's default split
  (`gpu_estimates` under `--json`: `given`, `default_split`, or `round_given` / `closing_given` when only one was
  given and the other is the default split's). The default split (0.8 and 0.5 hours at the plan's anchors) knows no
  scenario pack and was several times too low for the text pack in the G3 dry run: take `--gpu-hours`,
  `--round-gpu-hours` and `--closing-gpu-hours` from the pack's README for the decoding you use. The keeper's formula is
  unchanged.
- `preregister`'s refusal without `metric_confirmed` says what to do: show the plan sentence, then put
  `"metric_confirmed": true` in the decision; under a keeper `keeper confirm` is needed too, except in a campaign
  round, which registers under the campaign's confirmation. No behaviour change.
- The campaign report states the estimand: `decoding` holds the pinned deployment, `pinned_by` (`confirmation`,
  `first_round`, or null when no round was granted) and the line "decoding: sampled, temperature 0.7, top_p 1,
  max_new_tokens 1024, 4 samples per item (seeds 11, 12, 13, 14); scores estimate the expected score under this
  sampler" (greedy: "decoding: greedy, temperature 0, one sample per item"), which `campaign report` prints; the known
  limit `decoding` says that a sampled score estimates the expected score under the registered sampler, is not a
  greedy score and is expected not to be bitwise reproducible (inferred, not measured under sampling), that the
  sampled baseline's draw is cached by file hash and reused across rounds, and that a greedy score's determinism was
  checked by one control seed in the same container (AN-26), not across processes. `campaign verify` recomputes both
  from the deployment the closing and regression tests registered (and the confirmed one) and refuses a report that
  states another.
- Every campaign test runs on the model records the keeper kept at `evaluate`; `--final` and `--baseline` of
  `campaign close` are optional and only checked against the chain head's and the start files.
- `campaign close` checks and copies both models before the campaign turns `closing`, so a refused close leaves it
  open; `--skip-closing-test` (the person's) closes without the closing test, with the headline `closing_test_not_run`,
  never PASS. When a close that stopped had already tested C, that close shows C's result (`closing.c`, checked by
  `campaign verify`). The model copies the closing tests share are read-only while they are scored (files 0400,
  directories 0500).
- A campaign whose signed confirmation cannot be adopted (signed twice, a signature that fails, or other values than
  the campaign document) no longer stops the keeper: the keeper starts, `campaign_status` shows the state `damaged`
  (the states are `awaiting_confirmation`, `open`, `closing`, `closed` and `damaged`), and every other op of that
  campaign, its rounds' registration and evaluation too, refuses with AN-12 until the state directory is restored
  from a backup. The keeper writes no log, so nothing is printed at start; `campaign status` is where it shows.
- A signed confirmation is noted only when it holds the campaign's current values, and `campaign confirm` refuses
  (AN-14) a signed confirmation whose values are not the ones its sentence was built from. `campaign create` removes
  the binding it made only when the keeper refused the open itself, and the binding file first, so a failed removal
  never leaves half a binding.
- `campaign_status` shows `r_can_fund` (one bit for all regression sets) instead of an R wealth.
- A keeper that stopped between storing a campaign or round and appending its open envelope, or before noting a signed
  confirmation, repairs this when it starts.
- `campaign_open`, `campaign_add_regression`, `campaign_check_regression` and `campaign_close` are in `LONG_OPS`; the ops
  that may run several sealed tests (`SEQUENTIAL_TEST_OPS`: those two and `report`) wait one long deadline per test.

Changes for existing users:

- **Ordinary projects can no longer register a `non_inferiority` or `equivalence` clause** (`AN-7`,
  `registration.clause.type`). Only a campaign's regression sets use them. Reports never showed the clause type.
- `campaign_check_regression` is refused after the close, even where a stored result exists.
- The enrolled project's `report` runs the regression check and returns the final round result. `report` is in
  `SEQUENTIAL_TEST_OPS`, so the client of every project's `report`, campaign or not, now waits up to four long
  deadlines (`LONG_OP_TIMEOUT_S * (1 + MAX_REGRESSION_SETS)`) before it gives up.
- `gate` and `status` of an enrolled project no longer show FAIL against INCONCLUSIVE.
- The keeper's guarantee text has a campaign clause. `verify` still accepts the previous text, so 0.5.0 and 0.6.0
  reports verify as before.
- Round projects must live under the campaign root.

Known limits (read before running a campaign):

- Resolution falls with the data: 600 sealed rows per set (a target file of about 2,400 rows, taken only with
  `--accept-inconclusive` or a larger `--round-mde`) can see a gain of about 0.08 (0.0815), not 0.05; with
  `--accept-inconclusive` the keeper takes fewer rows still, and the visible gain grows further.
- A candidate whose R answers equal the start model's exactly has a zero-width interval and gets INCONCLUSIVE; the set
  counts as not held and the test costs R's alpha wealth.
- Confirmations and approvals are cooperative: they are only as strong as the user's account.
- Offline `verify` cannot detect a deleted record that nothing else names and binds a round result to its round by number
  and alpha numbers only (`OFFLINE_ROUND_LIMIT`); `--keeper` closes both.
- A crash that leaves an open attempt blocks `round-open` until `report` runs.
- Only the sampler, the seeds and the samples per item are pinned across rounds; the other statistical fields of a
  round registration (alpha, interval, planning effect, bootstrap) may differ between rounds.
- What the agent sees is not a score but is not nothing: the accepted bit, the alpha numbers, the S and C wealth,
  `r_can_fund` and the GPU hours (which include the keeper's own time on the regression sets) tell a round that
  failed on S from one that failed on R.
- GPU hours are driver-reported: the keeper does not check the seconds a round project's report sends; the per-round
  project GPU cap (1.5 times the estimate) and the backend budget setting are the driver's job and not yet wired. The
  GPU budget is fixed at the confirmation.
- The confirmation names the decoding mode only for a campaign created with `--deployment`; otherwise it says that
  the mode is not pinned until round 1, and only the report states it. Ordinary projects' reports and confirmations
  do not state the decoding mode (the 0.6.0 known limit stays).

Rules: AN-6, AN-7, AN-8, AN-12, AN-14, AN-15, AN-16, AN-18, AN-35 (the campaign rules; AN-26 stays the
greedy-decoding rule of 0.6.0).

## Changes in 0.6.0

The analysis code version stays `gatedtrain 0.3.0`: `gates.py` did not change, and the one change in `registration.py`
is an opt-in mode that is refused unless a path asks for it, so registrations made with 0.3.0 to 0.5.0 stay valid.

Registered greedy decoding for the AI-native path (design revision 26, rules REG-GREEDY and AN-26; see [Greedy
decoding](docs/ai-native.md#greedy-decoding)):

- Greedy is an **explicit opt-in registration mode**: `sampler.decoding: greedy` with `temperature: 0`, a `top_p` that
  is absent or 1, one evaluation seed and one sample per item. `temperature: 0` alone is still refused, and so is
  greedy decoding on every path that cannot check it (`ext-*`, Tier B, `check_contents` without `greedy_allowed`).
  Violations are refused with `REG-GREEDY`.
- **AN-26, the keeper's determinism check.** `evaluate_sealed` (the keeper and the in-process path) generates every
  greedy item once more under a control seed that the registration does not name, drawn by the keeper per arm and
  attempt, and refuses the attempt if the predictions differ. The check runs after the alpha grant: a refused attempt
  settles as not passed and costs its alpha. The refusal states no count and no prediction. The keeper compares the
  predictions itself and takes nothing about determinism from the container.
- No change to the gate statistics, the power plan or alpha-investing: the item is the resampled unit, so one sample per
  item is the K = 1 case of the same estimator. A greedy score is the greedy decoder's score; it is not comparable with
  a score at temperature above 0.

Known limits (read before registering greedy decoding):

- **vLLM's default batching is not deterministic.** On a GPU run of the VLM pack (Qwen3.5-0.8B, 512-token chain of
  thought, 399 items), 54 to 56 % of the items of the base model and 30 % of those of the trained model differed between
  two greedy passes with the default batching; the same seed in two processes differed as much, so this is batch-
  dependent numerics, not the seed. With `max_num_seqs=1` (one request at a time) the same runs gave 0 of 399 differing
  items for both models. vLLM's batch-invariant mode does not support Qwen3.5 (`GDN_ATTN`). AN-26 therefore fails
  closed: **a pack must pass a determinism probe (two passes, different seeds, on items outside the sealed set) before
  it registers greedy decoding**, or its sealed evaluations will be refused after spending alpha.
- **The text pack (`gatedtrain-pack-text-gsm8k`) has not been probed** and still needs `gatedtrain<0.6`; it does not
  register greedy decoding.
- The control pass runs in the same process as the registered pass, so differences between processes are not seen.
  A sampler whose outputs all agree under two seeds on the sealed set passes the check.
- **Reports and the owner's metric confirmation do not yet state the decoding mode.** It is in the signed registration,
  whose hash the report names. Stating it needs a change of the keeper's report and confirmation texts.
- A keeper older than 0.6.0 refuses a greedy registration (`REG-FIELD`, unknown sampler field `decoding`): upgrade the
  keeper's environment together with the driver and the pack.
- Packs that pin `gatedtrain>=0.5,<0.6` need a release that allows 0.6.

Rules: REG-GREEDY, AN-26.

## Changes in 0.5.0

The analysis code version stays `gatedtrain 0.3.0` (the gate statistics and registration semantics did not change),
so registrations made with 0.3.0 or 0.4.0 stay valid.

AI-native step 3a, a preview on Linux (see [Rootless containers, the local backend and the keeper's container (step
3a)](docs/ai-native.md#rootless-containers-the-local-backend-and-the-keepers-container-step-3a)):

- Rootless host setup: `gatedtrain setup host` prints one root script that sets up a rootless Docker daemon for the
  owner and one for the keeper user and removes the owner from the rootful `docker` group. gatedtrain never runs it.
- The local job backend: pack stages run their jobs in containers on the owner's rootless daemon (`ctx.backend`),
  with GPU accounting against the project's budget and a row per job in the host's GPU log; `gatedtrain project job
  list | logs | cancel` show and stop them.
- The keeper's container: `keeper serve --inference-image ...` runs a scenario pack's batch generator in a container
  of the keeper's own rootless daemon, on a copy of the model files the keeper hashed.
- `ext-launch` on a rootless host (`rootless = true` in the host file): the launch rules accept the owner's rootless
  daemon and print `--device nvidia.com/gpu=all` in place of `--runtime=nvidia --gpus all`.

Behaviour that changes for 0.4.0 users:

- `verify` exits 1 for a report signed by a 0.4.0 keeper: that report states the 0.4.0 guarantee, which was stated
  before rootful Docker access was checked. It also exits 1 against a 0.4.0 keeper (its `hello` does not state
  `owner_has_root_docker`), and for a report of a keeper that runs as the owner's own user (a test or development
  setup; before, only `--keeper` against such a keeper exited 1). `verify` exits 0 only when every report states the
  separate-user guarantee.
- Upgrade the keeper's environment (the venv `setup keeper` installed) together with the driver: the driver now sends
  the project with `hello`, and a 0.4.0 keeper states no rootful-access check.
- A scenario pack scorer whose id is also an ext evaluator row id is refused; before, the row shadowed the
  scorer at registration and `preregister` refused with an unclear message. Give the scorer its own id.

Fixes:

- The credential file-name scan no longer walks a read-only source that is itself one of the adapter's `scan_skip`
  directories (for example a job that mounts a runtime's `.venv` directly); the source's own name is still checked.
- `keeper confirm` without `--yes` and with no answer on stdin (a shell started without input) now says no answer was
  read and to rerun with `--yes` after reading the sentence.
- Importing a scenario pack or ext adapter plugin that uses `gatedtrain.testing` no longer makes CLI processes ignore
  the host file (`~/.config/gatedtrain/host.toml`); only the test helpers (`gatedtrain.testing.support`, `.ext`)
  default an unset `GATEDTRAIN_HOST_CONFIG` to an empty host file.

Rules: EXT-263, AN-17.

## Changes in 0.4.0

The analysis code version stays `gatedtrain 0.3.0`. A registration records `analysis_code_version` and is refused
when it differs from the running code; from this release that version names the gate statistics and registration
semantics, not the package release (`gatedtrain.ANALYSIS_VERSION`; design 05 section 3.7). It changes only when that
code's behaviour changes, so a registration made with 0.3.0 passes the analysis code version check under 0.4.0,
and one whose evaluators are Tier B, external-run or recipe evaluators stays valid. A Tier A stand-in (demo)
registration made with 0.3.0 does not: the stand-in evaluator's identity hash covers the stand-in model code, which
changed after 0.3.0 (oneDNN turned off in the CPU demo), so it pins an old hash and gates MISSING
(`evaluator_hash_mismatch`); register it again. The stand-in hash names the analysis version, not the package
release, so later releases do not change it by themselves. Lockfile backends, the ledger `writer_id`, the keeper's
`keeper_version`, the `setup keeper` install pin `gatedtrain==<version>` and `--version` still name the package
release that wrote them.

New required dependency: `cryptography>=50.0.2` (Ed25519 signatures of the AI-native keeper).

New in this release:

- Resumable external runs: `ext-collect` reads a resumed run as a chain of attempts with
  their cuts, keeps the records after a non-final attempt's last committed cut in the ledger as `orphaned` (consumption
  ledger schema 1.1; a 1.0 ledger reads as kept rows), and `impact --json` adds an `orphaned` section for resumed runs.
- AI-native projects, a preview: step 1, `gatedtrain project` (in process, CPU only), and step 2, the keeper daemon
  that holds the sealed items, registrations and alpha ledger and signs its records (`keeper`, `setup keeper`,
  `verify`, Linux only). See [AI-native projects (preview)](docs/ai-native.md). AI-native code is new in 0.4.0; a
  registration made with the library scorers of `gatedtrain.ainative.scorers` on unreleased main before 0.4.0 pins
  an older evaluator hash, which no longer matches the scorer: register it again (a new `preregister`).

Breaking for arm writers and for `ext-collect` ([MULTIMODAL-SPEC](MULTIMODAL-SPEC.md); [findings](docs/findings.md),
"Review of the 3.12 path fix" and "Review of PR 2"):

- A symbolic link anywhere in an `output_ref` path, or as an arm's `items.jsonl`, `eval_meta.json` or `merge.json`,
  is refused, also one that stays inside the arm. Write copies or hard links.
- `output_ref` paths must be in canonical form: relative, UTF-8, no NUL, no `.`, `..` or empty component
  (`outputs/x.png`, not `./outputs//x.png`).
- A merged arm's sources (`merge.json` `sources[].path`, or `run_dir` for `ext-from-nel`) must be absolute paths in
  normal form under the host's output root, or under the directory given to `ext-collect --sources-root` (a relative
  one is taken from the working directory). Arms that 0.3.0 merged from paths spelled with `.` or `..` record such
  paths and must be merged again.
- `ext-from-nel` reads each NeMo Evaluator run once, without following links: a `full_config.yaml` or
  `results.jsonl` that is a symbolic link, a FIFO or another non-regular file is refused, and the hashes recorded in
  `merge.json` are those of the bytes checked.
- Tests run as any non-root user (the launch fixtures run the container as the running user and its primary group).
  With `GATEDTRAIN_REQUIRE_CONTAINER_USER=1`, as in CI, the tests that need such a user fail instead of skipping.

Rules: EXT-RES-1 to EXT-RES-7 (resumable runs), MM-1 and MM-5 (arm writers).

Earlier releases are listed by their [git tags](https://github.com/gatedtrain/gatedtrain/tags).
