# Changelog

Release notes, newest first. Each release lists what is new and what changes for users of the earlier release. The
"Rules" line at the end of a release names the rules behind the changes; the [test reference](tests/README.md) maps
each rule to its tests.

## Unreleased

- Guard registrations: studentized cluster interval and cluster rules (AN-41, design revisions 33 and 35). Every clause of a
  guard registration on a pack with a cluster key carries `bootstrap_variant: studentized` (the superiority clause too, so
  the conjunction does not mix methods; the keeper requires it): the lower bound is theta_hat - q_(1-alpha)(t*) se_hat with the
  cluster-robust standard error and the bootstrap-t over resampled clusters, with 10,000 replicates seeded from the item-set
  hash. A pack without a cluster key keeps item resampling with the gate's default interval. The keeper refuses a
  registration whose sealed set has fewer than 30 clusters (`guards.MIN_CLUSTERS`), an effective number of clusters,
  (sum of the cluster sizes)^2 over the sum of the squared sizes, below 25 (`guards.MIN_EFFECTIVE_CLUSTERS`), or a cluster
  holding more than 12% of the items (`guards.MAX_CLUSTER_SHARE`); these are one refusal with one text for every set that fails
  any of them, which states the three constants and nothing taken from the set (no count, no effective number, no share, and
  not which rule failed), so a refusal tells the agent one bit about the whole set, costs no alpha and does not depend on the
  registration sent. The planning figures, the gate's achieved power and its MDE use the t quantile of the same interval, on
  0.85 of the effective clusters' K - 1 degrees of freedom at the registration's floor of 25 effective clusters, so the planned
  power is a lower bound of the gate's for accepted sets (largest model-minus-gate error 0.019 on the validation laws). The
  signed `guard_intervals` limit and the planning sentence state the measured size of a clause at its boundary from two
  simulations through the gate that they keep apart (one over 370,000 sets of many cluster-size laws with normal scores; an
  independent one over 215,000 sets of fresh laws and of sets at the edge of the rules): 1.13 times alpha_j on average, 1.2 to
  1.4 where the largest cluster holds 10.5% to 12% of the items or the effective number is near 25, and 0.8 to 1.8 by cell
  (Monte Carlo error up to 0.3), so the level of the conjunction is not held at alpha_j and the limit makes no mFDR promise;
  the known limit `guard_cluster_bit`, stated only in a report that uses guard clauses, names the one bit that a refused cluster structure answers about a sealed set (a report that uses no guards, schema 3 included, is unchanged). Known limits:
  heavy-tailed scores are not controlled (about 1.3 times alpha_j on average, up to about 2 in single cells; the keeper does
  not look at the scores' tails); bounded scores, correlated clauses and other item counts were not simulated; a given set
  can be worse than the average; the cluster labels are fields of the data the user supplies and are not checked; the report
  states the number of clusters and the effective number of clusters of each clause. Tests:
  `tests/test_an_studentized.py` (the slow oracle with an exact reference of the bound), `tests/test_an_effective_clusters.py`,
  `tests/test_an_report_effective_clusters.py`, `tests/test_an_guard_planning.py`, `tests/test_single_source.py`.
- Guard registrations: what the agent can change (AN-41): the keeper refuses a superiority-only registration on a pack that
  declares `guards_required` or a `cluster_key` (it skipped the required guards, the cluster resampling and `min_clusters`; a
  guard-failing candidate passed); a guard clause has exactly the fields `preregister` writes (an agent-chosen `estimator`,
  `bootstrap_variant`, seeds or sampling could make one clause MISSING for every candidate and so turn the driver's status
  into an oracle on the other clause); the clause-set binding covers every field of every clause, the bootstrap and the
  sampler and is also checked when an attempt is granted (a weaker set registered before the first attempt was evaluable
  after the strong set failed; `post_hoc` registrations of another set still evaluate and cannot PASS); the driver is told
  CRASHED only for an attempt that crashed after the grant. Tests: `tests/test_an_guard_registration_hardening.py`.
- Scorer declarations and the one-clause form (AN-41): a pack scorer used by a clause of the `clauses` form declares its
  `resolution` or `continuous: true` (read when the pack loads, hashed with the scorer only when declared; both together are
  refused at pack load; the library's scorers count as continuous), and `planning_sd_provenance: {source, n, date}` (required
  at `register`, stated on the clause line); a pack declares `smoke_items`, one to 100 `{prediction, label}` pairs that the
  keeper scores with the scorer of every clause at `register` and again before `evaluate` grants an attempt, so a scorer that
  fails on them is refused before any alpha is spent; the `clauses` form may hold one superiority clause and no guard, so a
  clustered pack that requires no guard registers in it. Tests: `tests/test_an_planning_sd_provenance.py`,
  `tests/test_an_smoke_items.py`, `tests/test_an_guard_registration_hardening.py`. A malformed pack scorer declaration (both
  `resolution` and `continuous`, a bad `guard`, `resolution` or `planning_sd_provenance`, a wrong code hash) is refused when the
  pack loads (the frozen snapshot), not at first use, and `register` tells the person which declaration is wrong instead of
  "not a scorer the keeper resolves with that hash". A project with a guard clause now runs end to end through the command
  line against a real keeper process (a fixture pack with a guard scorer, a cluster key and smoke items), and `verify`
  accepts the directory and refuses a re-signed report that hides the capability or edits its known limits; `keeper confirm`
  with guards found no base-model pack in any real project (`base_pack_of_project` looked for an output named `base_model`; the
  pipeline binds the base through the `preregister` input of that name), so a guard registration could not be confirmed outside
  the unit tests that mock it. Tests: `tests/test_an_guard_e2e.py`, `tests/test_an_guard_driver.py`.

- Setup and end-to-end fixes for the baseline asset (AN-38, AN-40): `gatedtrain setup keeper`
  (both modes) takes `--asset-lock FILE` and `--asset-dir DIR` and prints them into the unit's `ExecStart=`, and the layout
  file has the keys `inference.asset_lock` and `inference.asset_dir` (flag over file over default, as for the eval trees);
  the pair comes together or not at all, needs `--inference-image`, and each path is a plain absolute path a unit and a
  docker mount can carry; without them the unit is unchanged. `setup host` does not print them (its drop-in builds its own
  eval trees; the keeper owner adds the pair with `setup keeper`). `gatedtrain setup keeper --allow-label-free PACK`
  (repeatable) and the layout key `keeper.allow_label_free` print the label-free allowance into `ExecStart=` for both modes;
  one validator serves `keeper serve`, the command and the layout. `preregister` refused every `baseline_asset`
  registration right after the keeper signed it ("the registered base model is not the base model input"): it compared the
  registered base, the asset's manifest hash, with the hash of the base model input; it now uses `baseline_is_registered`,
  the rule `evaluate_sealed` already used. The driver refused the keeper's own signed claim of a `baseline_asset` attempt
  after alpha was granted, because it compared the claim's baseline identity with the baseline reference's hash;
  `KeeperTrust.evaluate` takes the baseline's identity, which `evaluate_sealed` already computed for the receipts. Tests:
  `tests/test_an_asset_setup.py`, `tests/test_an_allow_label_free_setup.py`, `tests/test_an_baseline_asset_e2e.py`.
- Report schema 4 (design revision 31): a project that registered generator assets, a sampler kind, label-free items,
  guard clauses or training data by reference gets a `schema_version` 4 report that lists them with the headline
  qualifiers "(no ground truth)", "(training data not verified by the keeper)" and "(public items)", the known limits
  `label_free`, `public_items`, `sampled_draws`, `seed_free`, `overlap`, `training_data`, `guard_noninferiority` (and
  `guard_visibility`, `guard_intervals`), each guard clause's result and the planning figures, and the guard project's
  headline; every other project keeps its version 3 report byte for byte (the golden check: a plain single-clause project
  through the real in-process keeper gives the same 7,737 bytes as 0.8.1). `verify` accepts versions 3 and 4 and refuses a
  version 3 report of a project whose signed registration used a capability. The signed `guard_intervals` limit says that the
  interval is a percentile or BCa bootstrap interval and that the level of the conjunction can exceed alpha_j; a later change
  of this series replaces the interval. Tests: `tests/test_an_report4.py`.
- Baseline from a base-weights asset (AN-38, design revision 32): `evaluate` runs the baseline arm of a `baseline_asset`
  registration with an empty, read-only, keeper-owned `/in/model` and the asset at `/assets/<name>`; the baseline's identity
  in the claim, the run records and the baseline cache key is the asset's manifest hash, and a baseline that lists files is
  refused before the grant. `evaluate_sealed` no longer requires the base model reference to hash to the registered base for
  such a registration. Known limit: the arm was run in tests with an empty read-only model directory and a fake runtime, not
  with a real container. Tests: `tests/test_an_assets.py`.

- Guard clauses, driver side and planning (AN-41): a `preregister` decision may name `guards` (`{scorer, margin}`; the name
  is the scorer's pack-declared one, the margin is within `max_margin`, the pack's `guards_required` must be named, keeper
  only); `gatedtrain keeper confirm` shows and takes one confirmation per clause and records them only after every one is
  `yes` (the output lists each clause's envelope hash when there is more than one); the driver and `verify` read the
  superiority clause of a registration in the `clauses` form. The keeper's `confirm_metric` op takes `role` and `clause`.
  The keeper plans the registered clause set on its sealed set (each clause at the per-clause power 0.8^(1/m), the planned
  power of each, the joint power as the product for the first three attempts, a guard's power at a true difference of 0
  and of minus half its margin, the smallest margin the set certifies, `conclusive_expected`); the person's superiority
  confirmation must carry the figures the keeper renders; the keeper refuses planning inputs other than the framework's,
  answers `register` with the figures, and refuses a set too small for the registered power unless the decision says
  `accept_inconclusive` (signed into the registration record). A pack may declare `cluster_design_effect` for its
  clustered items. The keeper also refuses a clause whose scorer's declared `resolution` exceeds a tenth of the clause's
  margin. Known limits: the plan figures are approximations (the planned power is a lower bound of the gate's for accepted
  sets; the joint power is the product, exact only for independent clauses and possibly too high for negatively associated
  clauses, which is what a guard exists for); the planning model's degrees-of-freedom share is replaced by a refitted one
  in a later change of this series. Tests: `tests/test_an_guard_driver.py`, `tests/test_an_guard_planning.py`.

- Guard clauses, keeper side (AN-41, design revision 31): a registration under the keeper may hold one superiority clause
  and up to two guard clauses in the `clauses` form. The scorer's `guard` and `resolution` declarations, the pack's
  `guards_required` and `cluster_key`, and the keeper's registration checks (own scorer, own name, `max_margin`,
  required guards, cluster key and at least 30 clusters, no `pairing`, no greedy decoding, no campaign).
  `registration._check_multi` accepts a library or pack scorer as a clause's evaluator. `evaluate` runs the generator once
  per arm and scores the same predictions with each clause's scorer (one score per clause, item and seed; a prediction any
  scorer cannot score crashes the attempt and costs alpha_j, with one text for every clause); the gate tests each clause
  at the attempt's alpha_j, resampling the pack's clusters, and combines them by `and`, with one spend and one payout or
  cost per attempt and `post_hoc` applied to each clause. The driver, the report's status and the driver's own status
  check see PASS, NOT_PASSED or CRASHED for a registration with guards; the keeper's claim response, gate summary, ledger
  entries and records carry no clause name, interval or failed status, so every non-pass gives the driver the same bytes
  (modulo the candidate's hash and the clock). The confirmation record gains `role` and `clause`: a guard's confirmation
  carries the sentence the keeper renders from the scorer and the margin, the superiority confirmation carries the
  clause-set sentence the keeper renders, and the clause set is bound to the sealed set at its first attempt (a registration
  of any project on that set with another clause set must be `post_hoc`). The confirmed sampler clause is matched as a
  whole (a seed list that is a prefix of the confirmed one does not match). Registrations without guards are unchanged.
  Known limits: the person who confirms is the keeper's owner and, in same-user mode, an agent can confirm what it
  proposed (the limit of the same-user keeper, AN-18); the driver cannot tell which clause failed, which limits what one
  attempt tells the agent but does not prevent it from learning about a guard through a second project with another
  clause set on the same sealed set (that project is `post_hoc`, cannot PASS and still costs one more bid, so the bound
  is the alpha ledger). The driver side (a `preregister` decision that names guards) follows. Tests:
  `tests/test_an_guard_clauses.py`, `tests/test_an_guard_scoring.py`, `tests/test_an_guard_leakage.py`,
  `tests/test_an_guard_confirmation.py`, `tests/test_an_sampler_kinds.py`.

- Label-free intake under a keeper (AN-40): `KeeperTrust.intake` took no `label_policy`, so `intake_seal` with
  `label_policy: none` failed with a TypeError, and after the keeper sealed such a set the stage counted the removed
  duplicates by parsing the file without the policy and refused the null labels. Both now carry the policy. Tests:
  `tests/test_an_keeper_trust_label_policy.py`, `tests/test_an_label_free_intake_e2e.py`.
- Hardening of the four capabilities below: `keeper confirm` shows the person the agent-chosen sampler values (the
  project's deployment clause) and `register` refuses a sampler kind unless a matching confirmation carries the clause the
  keeper recomputes; an asset edited
  while the keeper hashes it is refused at start (stat fingerprint before and after the hashing); a generator script is
  stat-fingerprinted before the environment record hashes the keeper's files, compared before the grant and after it, and a
  third comparison follows the container, keyed by the declared path and covering a link as well as its target; the file
  hash no longer follows a link or blocks on a FIFO; schema integers are bounded to the canonical range; the
  `generator_assets` op limits its names; a sampler kind whose worst-case confirmation clause could exceed 2000 characters
  is refused when the pack loads; a label-free or by-reference registration whose generator is not the registered pack's is
  refused at `register`. Known limit: the fingerprints are stat-based, so a change that keeps size and mtime, or an ancestor
  of the asset directory swapped away and back, is not seen. Tests: `tests/test_an_sampler_kinds.py`,
  `tests/test_an_assets.py`, `tests/test_an_label_free.py`, `tests/test_an_training_reference.py`.
- Label-free items (AN-40, design revisions 31 and 32): a pack may declare `label_policy: "none"` and scorers that
  declare `label_free` with a `label_free_statement`. The intake decision's `label_policy` is sent to the keeper, which
  refuses any non-null label under `none`, shows no label counts and records the policy; `register` requires the pack's
  policy to equal the set's, a `label_free` scorer, the person's confirmation with the fixed "No ground truth" sentence
  and the scorer's statement, and a keeper started with the new `--allow-label-free PACK` (the keeper owner's setting, in
  the signed environment record). Labelled projects are unchanged. Known limits: `setup keeper` does not print the option
  yet, and the report's qualifier and limit come with report schema 4. Tests: `tests/test_an_label_free.py`.
- Training data by reference (AN-42, design revision 31): a pack may declare `training_data: "reference"`; the project
  holds the manifest of the user's hashed training keys (`create_project(..., training=...)`), `intake_seal` seals the
  whole sealed-item file after the keeper's own overlap check (a nonzero overlap refuses, nothing accepts it) and
  `items_public` follows the pack's declared hash. The registration carries `training_data`; the keeper checks it
  against the intake record and the installed pack in both directions. New constants `MAX_OVERLAP_KEYS` (200,000) and
  `MAX_OVERLAP_KEY_BYTES` (16 MiB). `gatedtrain project create --training-data FILE` creates a by-reference project from
  the statement that a pack's tool prints; a file that is not a JSON object, or whose key list does not hash to its manifest,
  creates nothing. Known limit: the report qualifier and limits come with report schema 4. Tests:
  `tests/test_an_training_reference.py`, `tests/test_an_project_create_training_data.py`.
- Sampler kinds (AN-39, design revision 31): a scenario pack may declare sampler kinds (`sampler_schemas`) with a closed
  key set, types and bounds, a `determinism` (`seed_free` runs the control-seed check, `sampled` does not), `max_draws`
  (at most `limits.MAX_SAMPLED_DRAWS`, 8) and a measured `seconds_per_item_seed`. The registration holds
  `sampler: {kind, ...}` and `sampler_schema_sha256`; the keeper checks them against the installed pack and refuses a
  registration whose time budget cannot fit the generator's time limit. `is_greedy` stays the test of the LLM sampler
  only. A sampler without `kind`, or with `kind: llm`, and every registration that uses no kind are unchanged. Known
  limit: the pack measures `seconds_per_item_seed` at the schema's largest values. Tests: `tests/test_an_sampler_kinds.py`,
  `tests/test_an_rev31_declarations.py`.
- Generator assets (AN-38, design revision 31): a batch generator may declare `assets`, read-only directories (evaluator
  model weights, base weights, simulator code) that the keeper mounts at `/assets/<name>`. The keeper owner's asset lock
  (`keeper serve --asset-lock FILE --asset-dir DIR`) holds each asset's manifest hash and provenance; the keeper checks
  ownership and manifest at start and a stat fingerprint before each run; the registration binds `generator_assets` and
  `environment_sha256`, which are also in the baseline cache key and the signed claim and run records. Nothing changes for
  a pack that declares no assets (its registration and baseline key are byte-identical). Known limits: a `base_weights`
  `baseline_asset` registers but its baseline arm does not run yet; `setup keeper` and the layout file do not print the
  two new options yet. Tests: `tests/test_an_assets.py`.

Also, documentation only (no behaviour change; found by a CPU dry run of the published releases as a stranger would install
them; tests: `tests/test_docs_install.py`):

- README "Install": `pip install gatedtrain` from PyPI in a virtual environment, Python 3.12 or 3.13 only (and the
  `No matching distribution found` a newer Python gets), the stock Ubuntu case without `python3.12-venv`, the uv route
  without an administrator (`uv pip`, because `uv venv` has no pip), and that the agent and the packs are not on PyPI.
- Quickstart without sudo: "Start here" names `gatedtrain-pack-text-task` for your own labelled task (it named the
  GSM8K pack); a new section "The order of the steps": download the base model before creating a project, a project
  created earlier is dead (AN-5) and needs a new one, how to save the `setup guide` pipeline file, and that uv is needed.

## Changes in 0.8.1

An additive release: one new print-only command, a CI job and documentation. Nothing that exists changes behaviour;
scenario packs and the agent keep pinning `gatedtrain>=0.8,<0.9`. The analysis code version stays `gatedtrain 0.3.0`.

New:

- CI job `pypi-smoke` (`.github/workflows/pypi-smoke.yml`): installs gatedtrain from PyPI into a clean virtual
  environment and walks the synthetic scenario pack from `project create` to `project report` on the CPU (step 1: no
  keeper, container or GPU), on every pull request, on main, weekly and by hand for a chosen version. It does not run
  `gatedtrain-agent do` (this job does not install the agent), Docker or a GPU.
- The [quickstart without sudo](docs/sudo-free-quickstart.md) starts with "Start here": the text pack first (the
  vision pack and NeMo RL are advanced), same-user as the quick start, separate-user recommended when an agent operates
  the project, a table of what a PASS supports and does not support in each mode (the separate-user guarantee with its
  rootful Docker condition and its limits), and what `gatedtrain verify` prints and exits in each case.
- `gatedtrain setup guide --pack NAME [--base-dir ID=DIR] [--image REF]`: prints the ordered next steps for this host
  (administrator items first) and the pack's pipeline file with the parameters it can discover filled in; print-only,
  it writes and pulls nothing. Rule: AN-19. Tests: `tests/test_an_setup_guide.py`.

Known limits (also true of 0.8.0):

- A same-user keeper follows the procedure but does not protect the sealed data from your own account: a PASS is a
  consistency result, and `gatedtrain verify` exits 1 for it by design. Use a separate-user keeper for the claim that an
  agent could not read the sealed items.
- `gatedtrain keeper confirm` shows the same plan sentence whatever the scorer parameters and the margin are, so the
  person does not see them there: a design defect of the framework, still open.
- `setup guide` is print-only and discovers what it can from the host; it does not install, pull or start anything.

## Changes in 0.8.0

Campaigns for the AI-native path, design revision 30 (the owner tags `rev-30` of the design set when this
is released); see [Campaigns](docs/ai-native.md#campaigns). The analysis code version stays
`gatedtrain 0.3.0`: `gates.py` and the statistics did not change. Scenario packs and the agent that use campaigns pin
`gatedtrain>=0.8,<0.9`; a keeper older than 0.8.0 does not serve the campaign ops.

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
  later: the last accepted round's candidate), refused (AN-37) for a project that is not enrolled or a round that is
  no longer planned. A pipeline stage that only knows its project gets the chain head without a path from the agent;
  the client checks it against the project's own signed `round_open` record (AN-14 on a mismatch), and the
  in-process trust backend refuses it. The keeper and the client check the chain head's file names with one rule (1
  to 255 characters, no path, not `.` or `..`, no control character such as a tab or a newline): the keeper refuses
  such a start file at `campaign_open`, before anything is stored, and such a round candidate's file before the grant.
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
- An enrolled round project's `report` stage sends the round's driver GPU seconds (the sum its backend recorded for its
  jobs, `KeeperTrust.account_round_gpu`) to `campaign_account_gpu` as the round's running total before it asks for the
  round result, so the keeper's GPU reserve sees them (a greedy test campaign on a real GPU had to report them by hand);
  a refusal is a warning on stderr, never a blocked round result. `gatedtrain campaign account-gpu ROOT --round N
  --seconds S` is the person's correction, labelled driver-reported. `campaign status` (text and a `gpu` block in
  `--json`) and the report text show the driver-reported and the keeper's own hours, labelled, and their sum against the
  budget (the report text used to show the keeper's hours alone against the whole budget). A round whose driver GPU
  hours never reached the keeper (the report stage could not send them, or the round stopped before it) counts 0 and is
  listed: `campaign_round_plan` `driver_gpu_not_reported` (round numbers), `campaign status` `gpu.driver_not_reported`
  and the line "round N: driver GPU hours not reported" in `status` and `approve`, so an under-reported budget shows. A
  first total of 0 seconds is recorded as reported. The keeper's own hours in `status`, the round plan and the GPU
  reserve also count the containers an open attempt on S, C or R (of any project or campaign test) already ran (the
  rows its settle will sign), so `status` shows the hours rising after each arm's container, before the settle, and
  the round plan's hours left do not change when `campaign approve` settles an open attempt: the approval sentence
  stays valid.
- Keeper op `campaign_round_sizes`, addressed by an enrolled round project, and `KeeperTrust.round_sizes()`: the
  campaign's set sizes (S, C, each R set, the released rows; counts only, as confirmed). An enrolled round project's
  `intake_seal` plan shows them instead of the generic split of an ordinary project, which a greedy test campaign showed
  ("399 will be sealed") while the run used the campaign's sets. Only a project whose receipts hold its signed
  `round_open` asks the keeper; `campaign round-open --project` now syncs that record into the project's receipts.
- `campaign approve` shows the sentence it records once: in the prompt, or printed with `--yes`; and the GPU hours
  used, driver-reported and the keeper's own.
- `campaign create` prints the GPU estimates it used and whether they were given or are the keeper's default split
  (`gpu_estimates` under `--json`: `given`, `default_split`, or `round_given` / `closing_given` when only one was given
  and the other is the default split's). The default split (0.8 and 0.5 hours at the plan's anchors) knows no scenario
  pack: the text pack needed about twice as much per round in a greedy test campaign on a real GPU (1.77 GPU hours
  against 0.8) and 1.6 times as much for the closing test (0.82 against 0.5); take `--gpu-hours`, `--round-gpu-hours`
  and `--closing-gpu-hours` from the pack's README for the decoding you use. The keeper's formula is unchanged.
- `preregister`'s refusal without `metric_confirmed` says what to do: show the plan sentence, then put
  `"metric_confirmed": true` in the decision; under a keeper `keeper confirm` is needed too, except in a campaign
  round, which registers under the campaign's confirmation. No behaviour change.
- The campaign report states the estimand: `decoding` holds the pinned deployment, `pinned_by` (`confirmation`,
  `first_round`, or null when no round was granted) and the line "decoding: sampled, temperature 0.7, top_p 1,
  max_new_tokens 1024, 4 samples per item (seeds 11, 12, 13, 14); scores estimate the expected score under this
  sampler" (greedy: "decoding: greedy, temperature 0, one sample per item"), which `campaign report` prints; the known
  limit `decoding` says that a sampled score estimates the expected score under the registered sampler, is not a
  greedy score and is not guaranteed to be bitwise reproducible across runs (one repeated sampled evaluation in a
  second container differed; the signed text names no pack's numbers, see Known limits), that the sampled baseline's
  draw is cached by file hash and reused across rounds, and that a greedy score's determinism was checked by one
  control seed in the same container (AN-26), not across processes. `campaign verify` recomputes both from the
  deployment the closing and regression tests registered (and the confirmed one) and refuses a report that
  states another.
- Every campaign test runs on the model records the keeper kept at `evaluate`; `--final` and `--baseline` of
  `campaign close` are optional and only checked against the chain head's and the start files.
- `campaign close` checks and copies both models before the campaign turns `closing`, so a refused close leaves it open;
  `--skip-closing-test` (the person's) closes without the closing test, with the headline `closing_test_not_run`, never
  PASS. `--skip-closing-test` and `--abandon-pending` are the person's waivers: each asks for `yes` (or `--yes`) as
  `confirm` and `approve` do, and `--json` without `--yes` refuses (AN-18) before the keeper is asked. When a close that
  stopped had already tested C, that close shows C's result (`closing.c`, checked by `campaign verify`). The model
  copies the closing tests share are read-only while they are scored (files 0400, directories 0500).
- A campaign whose signed confirmation cannot be adopted (signed twice, a signature that fails, or other values than
  the campaign document) no longer stops the keeper: the keeper starts, `campaign_status` shows the state `damaged`
  (the states are `awaiting_confirmation`, `open`, `closing`, `closed` and `damaged`). Until the state directory is
  restored from a backup, `campaign_status`, `campaign_records`, `hello` and the same `campaign_open` again (its stored
  result, nothing spent) answer; a `gate` of a round attempt granted before the damage commits the attempt's settle
  and refuses (AN-12), and answers with that settle when asked again; every other op of the campaign and of its
  round projects (confirmation, regression sets, approval, round open and abandon, GPU accounting, regression check,
  close, and the round projects' registration, evaluation and report) refuses with AN-12. The keeper writes no log,
  so nothing is printed at start; `campaign status` is where it shows.
- A signed confirmation is noted only when it holds the campaign's current values, and `campaign confirm` refuses
  (AN-14) a signed confirmation whose values are not the ones its sentence was built from. `campaign create` removes
  the binding it made only when the keeper refused the open itself, and the binding file first, so a failed removal
  never leaves half a binding.
- `campaign_status` shows `r_can_fund` (one bit for all regression sets) instead of an R wealth.
- A keeper that stopped between storing a campaign or round and appending its open envelope, or before noting a signed
  confirmation, repairs this when it starts.
- A campaign id that is a project's id at the keeper, or a project id that is a campaign's, is refused (AN-37) before
  anything is stored: the keeper reads both from one namespace of `sha256:` ids.
- `campaign_open` refuses (AN-37) a `gpu_hours`, `round_gpu_hours` or `closing_gpu_hours` above 100,000 hours, the
  GPU-hour ceiling of 0.7.1's host file (`gpu_cap_h`), before anything is stored: a budget above it bounds nothing.
- `campaign_open`, `campaign_add_regression`, `campaign_check_regression` and `campaign_close` are in `LONG_OPS`; the
  ops that may run several sealed tests (`SEQUENTIAL_TEST_OPS`: those two and `report`) wait one long deadline per test.
- Keeper mode for campaigns (AN-27, AN-28 as for projects): every campaign op takes the mode the keeper observes for
  its own connection, never the mode of the op before it. An op that signs, grants or changes the campaign records
  the observed mode on every set of the campaign (S, C and each R) and in the campaign's own
  `campaigns/<id>/mode_seen.json` (once per mode, never removed); a refused op records nothing. The campaign's mode
  is the weakest of that record, its sets' records and the signed claims on them, so it only gets weaker. The claims
  of the campaign's own tests on C and R state that mode. `campaign_open` signs `keeper_mode` and
  `require_keeper_mode` (`any` or `separate_user`, fixed at the open; a requirement the keeper cannot meet for the
  peer is refused before anything is stored); from then on every op on the campaign that leads to a sealed test, and
  every op of its round projects (their registrations sign the stronger of the two policies), is refused (AN-28)
  when the campaign's mode does not meet it. `campaign_status` and `hello` for a campaign id state `keeper_mode` and
  `modes_seen` (a read records nothing); `hello` for a campaign id also states rootful access recorded on any of its
  sets (AN-21).
- The signed campaign report is `schema_version` 2: it states the mode of the close (`keeper_mode`, the campaign's
  weakest mode, so a round project's same-user op on S counts), `modes_seen` (each mode recorded for the campaign or
  any of its sets, with the first time) and `require_keeper_mode`; its guarantee text is the one of that mode (in
  same-user mode the text 0.7 states for a same-user project report), and in same-user mode its headline line in
  `summary` ends with the same qualifier a project report's headline carries ("(same-user keeper: procedure
  followed; sealed data not protected from the user's account)").
- `campaign verify` anchors on the keeper as `verify` does: the keeper's claim weakened by the kernel's answer about
  the process that listens on its socket (AN-29; a claim of separate-user mode from the reader's own uid, or from
  the account that wrote the campaign directory, is refused, exit 3). It states the mode with `verify`'s fields
  (`keeper_mode`, `effective_mode`, `mode_basis`, `mode_sources` with `round_projects`, `mode_unknown`,
  `receipt_modes`, `mode_note`, `require_keeper_mode`): the weakest of that claim, the report's mode, every round
  project's and every signed claim on S, C and R. A version 2 report whose `keeper_mode` contradicts its text, is
  stronger than a claim it exports or than its own `modes_seen`, names another policy than the open, or whose headline
  line lacks (or carries without cause) the same-user qualifier is refused (AN-14), and so is a report at any other
  version than 2. The campaign's policy, and any round project's, is checked against the evidence (AN-28, exit 3,
  also under `--accept-mode`). `campaign verify --accept-mode same-user` turns exactly a same-user result with every
  round project verified into exit 0, as `verify --accept-mode same-user` does; without it, exit 0 needs a
  separate-user effective mode (same-user from any source, a round project's own evidence included, or an unknown
  mode exits 1). Without an anchor on the keeper the output warns that the mode is as stated by the holder of the key.
  Each round project's own `verify` warnings are kept (`round_warnings`: `[{round, warnings}]`) and shown as one line
  per round ("round N project: ...") when the campaign's own lines do not already state them; such a round keeps the
  exit at 1.
- Every `campaign` command that asks the keeper states the observed mode as the project commands do: the mode
  line first in the text, `keeper_mode` in the `--json` data and, in same-user mode, the mode line among the JSON
  warnings. The mode is the weakest of the keeper's statement for the campaign (`hello` and `campaign_status` name the
  campaign) and this client's check of its listener (AN-29; `CampaignTrust.keeper_mode`). `campaign status` also shows
  `modes_seen`; `campaign close` and `campaign report` state the report's mode (`report_keeper_mode`; weakened by the
  check when the command asked the keeper, with a line that says so; `campaign report` of a kept report, which asks
  no keeper, ends its mode line with "(as the report states)"), and the report text's headline line carries the
  same-user qualifier. `campaign create --require-keeper-mode separate-user` (as `project create`) refuses a keeper
  whose effective mode does not meet it before anything is made, and the keeper holds the requirement itself
  (AN-28). `project status` of an enrolled round project qualifies its one-bit line in same-user mode like a gate
  line.

Changes for existing users:

- **Ordinary projects can no longer register a `non_inferiority` or `equivalence` clause** (`AN-7`,
  `registration.clause.type`). Only a campaign's regression sets use them. Reports never showed the clause type.
- `campaign_check_regression` is refused after the close, even where a stored result exists.
- The enrolled project's `report` runs the regression check and returns the final round result. `report` is in
  `SEQUENTIAL_TEST_OPS`, so the client of every project's `report`, campaign or not, now waits up to four long
  deadlines (`LONG_OP_TIMEOUT_S * (1 + MAX_REGRESSION_SETS)`, 15,600 s with the defaults) before it gives up.
- `gate` and `status` of an enrolled project no longer show FAIL against INCONCLUSIVE.
- The keeper's guarantee text has a campaign clause. `verify` still accepts the previous text (`KEEPER_GUARANTEE_V2`),
  so the reports of 0.5.0 to 0.7.x keepers verify as before, and reads the separate-user mode from it: a version 3
  report of a 0.7.x keeper keeps the check that its `keeper_mode` agrees with its text, a version 2 report of a 0.5.0 or
  0.6.0 keeper keeps its mode (it does not become `mode_unknown`), and `verify --accept-mode same-user` accepts a
  project that holds such a report as it accepts one with the current text. The other way round, a 0.7.x `verify` does
  not know the new text: for a separate-user report of a 0.8.0 keeper, an ordinary project's too, it warns "the report
  states a guarantee this version of gatedtrain does not know: its separate-user claim is not established" and exits 1,
  so upgrade the clients with the keeper.
- Round projects must live under the campaign root.

Known limits (read before running a campaign):

- Resolution falls with the data: 600 sealed rows per set (a target file of about 2,400 rows, taken only with
  `--accept-inconclusive` or a larger `--round-mde`) can see a gain of about 0.08 (0.0815), not 0.05; with
  `--accept-inconclusive` the keeper takes fewer rows still, and the visible gain grows further.
- A candidate whose R answers equal the start model's exactly has a zero-width interval and gets INCONCLUSIVE; the set
  counts as not held and the test costs R's alpha wealth.
- Confirmations and approvals are cooperative: they are only as strong as the user's account.
- Offline `verify` cannot detect a deleted record that nothing else names and binds a round result to its round by
  number and alpha numbers only (`OFFLINE_ROUND_LIMIT`); `--keeper` closes both.
- A crash in the middle of a round's sealed test leaves an open attempt. The next `campaign approve` or `round-open`
  settles it as the keeper's other ops do (gated when its per-item records were stored, else not passed), so the
  round shows `crashed` and the next round opens without the crashed project's `report`. Both settle only after the
  checks that do not need the settled round, so an op refused for the owner uid, its arguments, the sentence's
  campaign or round, a missing approval, a used project or the mode policy leaves the attempt open.
- `campaign round-open` without the person's approval of the next round is refused with the field `approval` before
  any admission field (`round`, `max_rounds`, `max_consecutive_fails`, `s_wealth`, `r_wealth`, `gpu_hours`), even when
  the round could not be admitted. A caller that acts on the refusal field gets the approval first and meets the
  admission refusal only on the next `round-open`; `campaign approve` checks admission itself, so the person sees an
  admission refusal there before an approval is recorded.
- Only the sampler, the seeds and the samples per item are pinned across rounds; the other statistical fields of a
  round registration (alpha, interval, planning effect, bootstrap) may differ between rounds.
- What the agent sees is not a score but is not nothing: the accepted bit, the alpha numbers, the S and C wealth,
  `r_can_fund` and the GPU hours (which include the keeper's own time on the regression sets) tell a round that
  failed on S from one that failed on R.
- GPU hours are driver-reported, a cooperative number: the keeper does not check the seconds a round project's report
  sends, and when it refuses them (a larger total on record, a closed campaign) the report stage only warns on stderr
  and still returns the round result, so a driver that sends too little or nothing is not stopped (the round is then
  listed as not reported). The per-round project GPU cap (1.5 times the estimate) and the backend budget setting are the
  driver's job and not yet wired: the driver does not yet set a per-round GPU budget on the round project (the design's
  hours left, capped at 1.5 times the round estimate); the keeper's reserve rule uses driver-reported hours. The GPU
  budget is fixed at the confirmation.
- **Generator time limit.** Every campaign test arm runs under the keeper's generator time limit, the one the scenario
  pack's batch generator declares (1,200 s per arm when it declares none). In a greedy test campaign on a real GPU an
  arm of a regression set's closing test was killed at 1,211 s: a trained model ran 1.4 to 1.8 times slower than its
  base model, and a root job was also running on the same GPU (when it started and how much it slowed the arm were not
  measured), so plan the sets and the decoding for the trained model's speed and a GPU that other jobs may share. A pack
  may declare a longer limit only when it fits the keeper's wait for an evaluation: at most (3,300 s - GPU wait) / 2 per
  arm, which is 1,200 s with the default 900 s GPU wait and grows when the owner lowers `--gpu-wait-s` (0.7.1).
- **Separate-user campaigns were not tested with a real second OS user.** Their guarantees were tested only in process
  (an owner uid other than the test user's) or with injected kernel answers, never with a real second OS user and
  keeper (as for the separate-user path of 0.7.0); check it by hand on a host with a real keeper user before relying
  on it.
- Sampled scores are not guaranteed to be bitwise reproducible across runs. Measured for the text pack (its base model,
  Qwen3-0.6B, on 1,595 items that are not sealed, temperature 0.7, 4 samples per item under 4 seeds): two runs of one
  sampled evaluation in two containers gave bitwise identical prediction lines for 3,404 of 6,380 samples (every sample
  of the first seed and about 600 of each other seed's), per-item means that differ on 384 of 1,595 items, and
  accuracies within sampling error. Another pack, model or sampler may differ; the report's signed `decoding` limit
  states the fact without these numbers.
- The confirmation names the decoding mode only for a campaign created with `--deployment`; otherwise it says that
  the mode is not pinned until round 1, and only the report states it. Ordinary projects' reports and confirmations
  do not state the decoding mode (the 0.6.0 known limit stays).

Rules: AN-6, AN-7, AN-8, AN-12, AN-14, AN-15, AN-16, AN-18, AN-21, AN-27, AN-28, AN-29, AN-37 (the campaign rules;
AN-26 stays the greedy-decoding rule of 0.6.0).

## Changes in 0.7.2

On top of 0.7.1. Additive: no signed text, schema or recorded hash changes, and `setup host` prints the same script.

- **`gatedtrain setup eval-tree` (AN-36).** A pack with a batch generator (the text and VLM packs) needs an eval tree
  mounted into the keeper's container, and the only builder was the root script of `setup host`. For a same-user keeper
  the command prints a user-level script (no sudo; it needs `uv`) that installs a standalone CPython and builds the eval
  venv from the pack's hash-pinned requirements under `gatedtrain-keeper-eval` beside the keeper's state directory
  (`--root`, or the layout key `[eval_tree] root`). The requirements are validated by the code `setup host` uses. The
  script never clears a directory and never adopts a root that holds other files (a symbolic link or a non-empty directory it did not make is refused), is idempotent (a record of the requirements' sha256 and the CPython version is written last; either one changing stops it), removes group
  and other write bits (uv leaves a mode 0666 `.lock` file, which the keeper refuses), and ends with `setup eval-tree
  --check`, a read-only check by the keeper's own rule (AN-13), run as your uid and saying so (it answers for a same-user keeper only), that lists at most 20 problems and counts the rest. The CPython comes from uv's download and is not pinned by gatedtrain; the keeper's start-time hash of the tree is what records it.
- **What does not change.** The keeper's rule for an eval tree (owned by its uid or root, writable by no one else) is
  the only authority and gets no new switch. A separate-user keeper refuses a tree you own at start, so the command
  cannot weaken that mode. A user-owned tree is part of same-user mode: it is not sealed from your account and the
  keeper checks and hashes it at start only. The default eval root is a sibling of the state directory, never inside it.
- **Layout.** `setup layout --for eval-tree`; the new table `[eval_tree]` and the `--requirements` flag of the
  existing `[inference] eval_requirements` key.
- **Help text.** `--eval-tree` no longer calls the tree "root-owned": a same-user keeper's tree is owned by the user.
- **Not done.** A sudo-free eval tree for a separate-user keeper (the keeper's tree must be owned by its uid or root).
  Container images for the NeMo RL packs are not part of this release.

Rules: AN-36 (new), AN-20 (the requirements validator is shared), AN-34 (a new scope).

## Changes in 0.7.1

On top of 0.7.0. Implements design revision 28 (tag `rev-28` of gatedtrain-design).

Owner-side settings that used to be code constants or environment variables are now keys of the host file. Defaults
and every recorded hash are unchanged unless a key is set:

- **Host file keys.** `gpu_mem_limit_gb` and `gpu_cap_h` (numbers above 0), `input_roots`, `interpreter_trees`,
  `interpreter`, `mirror_root`, and `[packs.<name>]` tables of absolute paths. `smoke_verdict` and `smoke_problems`
  take the bounds as parameters; `ext-launch` and `ext-collect` pass the host's. The numbers and the pack tables enter
  `host_config_sha256` only when set.
- **The two numbers are owner-side and bounded.** `gpu_mem_limit_gb` is at most 1024 and `gpu_cap_h` at most 100000
  (`launch.MAX_GPU_MEM_LIMIT_GB`, `launch.MAX_GPU_CAP_H`; fixed, not settings): a larger value is refused, because a
  bound no real card or node can reach checks nothing. Only the owner's host file sets them, no variable or flag does,
  and `host_config_sha256` binds them. `GATEDTRAIN_GPU_CAP_H` in the printed command is now the exact value (it was
  rounded to six digits, so 1000.4 was enforced as 1000), in plain decimal.
- **Deprecated variables.** The `GATEDTRAIN_EXT_*` layout variables are deprecated and removed in 0.9.0, and so are a
  pack's runtime variables (for example `GATEDTRAIN_PACK_TEXT_GSM8K_RUNTIME`). Every `ext-*` command prints a stderr
  line naming each one that is set and the host file key that replaces it. A variable and its host file key
  (`input_roots`, `interpreter_trees`, `interpreter`, `mirror_root`, `[packs.<name>] runtime_dir`) set to different
  values is refused (EXT-HOST): the variable never outranks what the owner wrote. Equal values, or either alone, work.
  `GATEDTRAIN_EXT_HOST_WORK` and `GATEDTRAIN_EXT_OUTPUT_ROOT` still override the file, as in 0.7.0.
- **Keeper options.** `keeper serve` and `setup keeper` take `--gpu-wait-s`, `--gpu-busy-mib` and `--eval-python`; a
  non-default value is in the signed environment record. The wait is bounded by the client's deadline less the slack,
  and the busy threshold to 1 TiB (a threshold above the GPU's memory still turns the check off: it is signed when
  set). A bad flag value is reported under its own flag. The three layout rows 0.7.0 reserved for them (`[gpu] wait_s`,
  `[gpu] busy_mib`, `[inference] keeper_eval_python`) are supported in both `setup keeper` modes, validated like the
  flags and printed into the unit; a flag beats the layout; they need `--inference-image`.
  `rowkit.runtime_dir(..., pack=)` reads the host file's `[packs.<name>] runtime_dir`. `launch.pack_setting` reads any
  pack setting.
- **Downgrading.** gatedtrain 0.7.0 refuses a host file that holds any key new in 0.7.1 (it lists the keys it knows);
  remove the new keys before going back.

Constants that were copied or tied to one machine now have one name and one place. Nothing here changes a registration,
a signature, a ledger or a report, except where marked as a change:

- **One source for each shared constant.** The alpha-investing starting wealth and payout are computed from
  `TARGET_ALPHA`, and the guarantee texts quote it; `PILOT_SIGMA` is the scorers' `PLANNING_SD_BOUND`; the keeper's long
  operation timeout is the sum of `GPU_WAIT_S`, two generator time limits and `EVAL_SLACK_S`; the 64 MiB data limit, the
  96 MiB request cap derived from it and the predictions cap live in `ainative/limits.py`; the container shared-memory
  size, the GPU-hour ceiling, the NeMo Evaluator commit, the bootstrap variants, the metric directions, the prototype
  tags and the default rows per shard are each defined once. `tests/test_single_source.py` pins the trust constants and
  checks every one of these.
- **Tier B launcher (`backends.nemo_rl.launch_spec`, prototype).** The docker launcher no longer defaults `work_dir` and
  `hf_cache` to directories of one host: both are required and a call without them raises `ValueError`. The GPU
  architecture list is no longer fixed at `8.9`: pass `cuda_arch` (for example `"8.9"`) to export `TORCH_CUDA_ARCH_LIST`
  and `FLASHINFER_CUDA_ARCH_LIST`; without it the command has neither. `shm_size` is a parameter (default `32g`).
  `DEFAULT_WORK_DIR` and `DEFAULT_HF_CACHE` are removed.
- The NeMo RL commit is written once (`families.nemo_rl.NEMO_RL_COMMIT`; the short form, the image tag and the source
  directory derive from it); the executor's option list is derived from its limit table; job defaults (`6 h`, 3 attempts,
  poll interval) and the rootless socket address (`launch.rootless_docker_host`) have one name each; `PROJECT_FILE` names
  `project.yaml`. The text of `gatedtrain setup host` is byte-identical to 0.7.0 apart from the version number it prints (checked for both
  script variants).
- `docs/configuration.md` lists the fixed trust values and why they are not settings.
- `gatedtrain export-gsm8k` takes its default rows per shard from `tierb.DEFAULT_ROWS_PER_SHARD`; the value is unchanged.

Rules: AN-35, EXT-264, AN-34 (three rows supported).

## Changes in 0.7.0

Implements design revision 27 (tag `rev-27` of gatedtrain-design). Rules AN-27 to AN-34 and IMG-1 to IMG-9.

The AI-native path no longer needs sudo by default, and a result states the keeper mode that produced it (see [Keeper
modes](docs/ai-native.md#keeper-modes) and the [quickstart without sudo](docs/sudo-free-quickstart.md)):

- **Behaviour change: `gatedtrain setup keeper` now prints a same-user setup by default.** The commands run without sudo:
  a keeper under your own OS user, a state directory under your XDG data directory (mode 0700), a systemd user unit and
  the socket under `$XDG_RUNTIME_DIR`. The old output (the keeper user, the root-owned environment, `sudo`) is
  `gatedtrain setup keeper --mode separate-user`, unchanged. `--user` and `--venv` are refused in same-user mode
  (AN-30), `--packages` is ignored there with a warning (the keeper runs from the current environment). Scripts that
  parsed the old default output must pass `--mode separate-user`; without `--mode` the command adds one warning saying
  so (JSON `warnings`, stderr in text mode), and an explicit `--mode` has none. The printed same-user block is one
  script: its first line is `set -e` and every check exits non-zero, so a state directory that is shared or not yours
  stops it before the unit is written and `systemctl --user enable --now` runs (run it with `sh FILE`, or paste it
  whole). The `gatedtrain` command the unit runs is the one next to the Python that ran the setup (the PATH is not
  searched, another environment's command could be there); `--executable PATH` (layout: `[same_user] executable`)
  names another one, for example a link at a plain path when the venv's path holds a space, `%` or `$`. Only the
  paths that reach `ExecStart=` must be plain: a home or `XDG_CONFIG_HOME` with a space no longer blocks the unit
  directory. A path or Docker host with a non-printable character (escape, NUL, a line or bidi separator) is refused in
  both setup commands and the layout file, and the printed commands escape any that remains.
- **The keeper mode is an observed fact, signed and sticky.** The keeper derives `separate_user` or `same_user` from
  its uids, its state directory and the uid of each peer, never from an option (AN-27); the mode is in `hello`
  (`keeper_mode`, `mode_facts`, `modes_seen`; `same_user` stays), in the signed environment record and in every
  registration, claim and report. A sealed set only ever gets weaker: once served in same-user mode it stays so, and a
  set served in both modes says so. The client reads the kernel's credentials of the listener on the socket
  (`SO_PEERCRED`) and a claim of separate-user mode never upgrades a result without it; a keeper that claims another uid
  while the kernel names the client's own is refused (AN-29).
- **New guarantee text, legacy text still recognised.** A same-user keeper states "the keeper ran under the same OS user
  as the owner (same-user mode). It followed the procedure: ... these records show that the procedure was followed, not
  that the sealed data stayed unseen. ..." instead of "(a test or development setup)". Reports with the old text still
  verify and still warn. Every surface prints a mode line (`keeper fingerprint`, `project create --keeper`, `project
  plan`, every stage of `project run`, `project status`, `keeper confirm`, `report.md`, `project report`, `verify`) and,
  in the JSON envelope, `data.keeper_mode`; in same-user mode `project run`, `project status`, `project report`,
  `project plan` and `project create` also add the mode line to `warnings`, and a same-user PASS (a gate line or a
  report headline) carries the qualifier. The intake plan no longer says the data "will be sealed" without it.
- **`--layout FILE` for `setup host` and `setup keeper` (AN-34).** One TOML file replaces the path flags (`gatedtrain
  setup layout` prints a complete, commented one with the effective defaults). A flag beats the file, the file beats the
  default; the printed commands start with the file's path and SHA-256 and the source of each non-default value, and
  `data.layout` records the same. `schema_version = 1` is required; the file is read without following symlinks, has a
  size cap, and is only printed, never read by the keeper. The `[gpu]` table (`wait_s`, `busy_mib`) and
  `[inference] keeper_eval_python` are reserved: a layout that sets them is refused until the keeper has those options.
  `[host] eval_python_root` is new (layout only). `setup host`'s flags no longer show their defaults as argparse
  defaults; the output is unchanged.
- **Report `schema_version` 3.** It adds `keeper_mode`, `modes_seen`, a `keeper_mode` per attempt and
  `require_keeper_mode`. Version 2 reports are still verified, their mode read from the signed guarantee text; a
  version 3 report whose mode contradicts its text is refused (AN-14).
- **`project create --require-keeper-mode separate-user`** (default `any`) fixes, in the registration, that the project
  accepts a separate-user keeper only. It is refused up front on a same-user keeper, enforced by the keeper at
  `evaluate_sealed`, `gate` and `register`, and by `verify` (exit 3), also under `--accept-mode` (AN-28).
- **`gatedtrain verify --accept-mode same-user`.** Exit 0 stays reserved for a separate-user result. A same-user result
  still exits 1; with the option, exactly that result (not a rootful-access, revision 23 or unknown text) exits 0 and
  ends with `ACCEPTED WEAKER MODE: same-user (...)` and keeps the consistency warnings of the strict path (an anchor
  that is not the keeper still warns that deleted records cannot be seen); the JSON data has `accepted_weaker_mode`,
  `keeper_mode` (the effective mode, never the keeper's unverified claim), `effective_mode`, `mode_basis` and `mode_sources`
  (`keeper_claim`, `kernel_attestation`, `report`, `receipts`). The effective mode is the weakest of all of them: the
  `keeper_mode` of every signed registration and claim receipt counts too, a report stronger than the receipts it
  covers or with contradicting `modes_seen` or attempts is refused (AN-14), and a project with keeper receipts but no
  stated mode says "mode unknown" and exits 1. The project commands print the weaker of the keeper's statement and
  this client's check; the keeper's set mode also reads the `keeper_mode` of its signed claims and
  registrations (so deleting `mode_seen.json` cannot make a set stronger) and `intake` enforces `--require-keeper-mode`.
- **`gatedtrain setup check`** names the outside prerequisites (rootless Docker, `uidmap`, subordinate ids, user
  namespaces, rootless networking, the NVIDIA driver and CDI spec, the systemd user session, lingering, the memlock
  limit, `ptrace_scope`), says which ones an administrator has to provide, reads the host only and exits 1 when a
  required one is missing or unknown (AN-32, AN-33).
- **The image lock replaces hard-coded image IDs.** Code names logical images (`nemo-rl/tierb`,
  `nemo-rl/tierb-uid1000`, `nemo-rl/tierb-rootless`); the accepted IDs live in `data/image-lock.json`, shipped with the
  release, plus your own `$XDG_CONFIG_HOME/gatedtrain/images.json` that can only add user-built images; no environment
  variable, flag or project file supplies an accepted ID, and the config cannot name an ID the lock lists (IMG-1 to
  IMG-4). The module attributes the published packs import
  (`NEMO_RL_IMAGE`, `NEMO_RL_IMAGES`, `NEMO_RL_UID1000_IMAGE`) are kept, computed from the lock; `accepted_images(logical)`
  also reads your config. Registrations that name the two earlier IDs keep verifying.
- **`gatedtrain --json image list` prints the sha256 of the lock it read** (`lock_sha256`), informational until
  release hashes are published to compare it with. (`--json` is a top-level option: `image list --json` is a usage
  error; the image READMEs and the build script's usage said so wrongly and are corrected, and a test now parses every
  documented `gatedtrain` command line with the real parser.) The `nemo-rl/tierb-uid1000` lock entry records no
  Containerfile hash: the maintainer image was built from the file before it took `BASE` as an argument (same chown
  list), so the shipped file's hash would claim a build that did not happen. `containers/nemo-rl-tierb/build.sh` prints
  the `image add` command for a tag that already existed WITHOUT `--recipe-commit` and `--containerfile-sha256`
  (nothing in that run vouches for the image), so `image add` refuses it until you supply the true provenance.
- **Report requests degrade one thing at a time.** A project directory under `jobs/` without its `job.json` (a submit
  cut short) is no job and no longer fails the image list; when only the trainer images cannot be read the job totals
  are still sent, with a warning; the retry without `images` happens only for an older keeper's exact `compute`
  refusal (a keeper that predates `images`), never for another AN-10 refusal. Warnings raised below a command are
  queued in `output.notice_scope()` (entered by `cli.main`) and carried by `emit`; a library caller outside a scope gets
  them on stderr at once, or reads them with `output.drain_notices()` inside its own scope.
- **`gatedtrain image list|check|add`** (IMG-5, IMG-6). `image add` records an image you built, at a terminal or with
  `--yes`, and only adds. It is recorded for provenance only: packs adopt `accepted_images(logical)` in a later release,
  so for now it changes nothing for gating.
- **Image provenance in the report.** The driver declares each trainer image of the project's jobs, the keeper checks it
  against its own copy of the maintainer lock and signs both, `report.md` has a line per image, and `verify` warns about
  a user-added image or for jobs without a declared image block; `--require-maintainer-images` makes either exit 1, and
  also exits 1 for a report that lists no image at all (no backend totals, zero jobs, an empty list). The keeper signs
  no row that contradicts itself (an unlisted ID is never `maintainer-built` or `source: lock`; a repeated ID is
  refused), `verify` refuses a malformed image entry (AN-14) instead of crashing, and the report carries the sha256 of
  the keeper's shipped lock, the hash of the very bytes it checked, which `verify` prints with the note that in
  same-user mode the file is writable by you and no release hash list is published yet (IMG-7 to IMG-9).
- **Build recipes** in `containers/`: `nemo-rl-tierb` (a script and notes to build the Tier B image), `nemo-rl-rootless`
  (the derived image for rootless Docker) and the updated `nemo-rl-uid1000`. New pages: [Quickstart without
  sudo](docs/sudo-free-quickstart.md) and [NeMo RL on a rootless host](docs/rootless-nemo-rl.md).

Known limits (read before relying on a same-user result):

- **Same-user mode is meaningfully weaker.** Against an agent with a shell, it does not protect the sealed items, the
  labels, the alpha ledger or the signing key; it shows that the procedure was followed, not that the data stayed
  unseen. The reports and every surface say so; harden with `--mode separate-user` and new data.
- **The kernel check (AN-29) holds for the reader's own account and the account that owns the project files.** It
  compares the listener's uid with the verifier's own and with the uid that owns the project directory and
  `trust/keeper.json` (the account that wrote the records): a keeper of either uid that claims separate-user mode is
  refused. A reader under a third account (an admin, CI) must anchor with a fingerprint taken from the real keeper.
- **Offline, `separate_user` means "stated by the key holder".** With `--fingerprint` or no anchor, the mode is what the
  signed records say; on a same-user keeper the key holder is the user's own account, so the statement can be forged by
  the account it is meant to guard against, and a fingerprint kept away from the agent does not prevent it (the key is
  readable by the user). Such a result exits 0 with the warning "the mode is as stated by the holder of the key", the
  line `mode as stated in the signed records: separate_user` and `data.mode_basis` (`kernel_attestation`,
  `signed_records` or `report_text`). `keeper fingerprint` prints this limit. Use `--keeper` against a separate-user
  keeper.
- **Kernel attestation is Linux-only.** Where the kernel's answer about the listener is unavailable, a keeper's claim of
  separate-user mode never upgrades the result: it counts as same-user, noted as unavailable.
- **Image provenance is the driver's declaration, checked only against the keeper's own lock.** The keeper recognises
  an image ID (it is in its lock or it is not); it never saw which image ran, and the job records are the driver's.
  `report.md` and `verify` say "not observed: job records are the driver's". The lock's sha256 that `verify` and
  `image list` print is informational until release hashes are published.
- **The owner image config is not a security boundary against an agent running as the owner.** `HOME` and
  `XDG_CONFIG_HOME` locate it, so a same-user agent can run `image add --yes` or write it. The reliable signal is the
  keeper's `user_added` flag in the signed report (with the lock's sha256), which holds when the keeper's code is outside
  the agent's reach (a separate-user keeper). `--require-maintainer-images` is the strict reading.
- **A report without an image block is only a warning unless `--require-maintainer-images` is given.** The warning is
  for a report that counts jobs but lists no image; a report that ran no jobs is silent without the flag (a warning on
  every such report would carry no information) and fails with it. The job records are in the agent-writable project;
  the image block is the driver's declaration, not proof of what ran. A project with no report at all fails
  `--require-maintainer-images` ("no report states any trainer image").
- **The build recipes need a source checkout.** `containers/` is not shipped in the wheel or sdist (only the lock is).
- **A source build of the trainer image is not bit-reproducible.** Base images are pulled by tag, so its ID is host and
  time specific; the recipe provenance, not the ID, is the audit trail.
- **`NoNewPrivileges=yes` in the same-user keeper unit is unverified against rootless Docker** (no Docker was available
  to try it); drop the line if the keeper cannot start its inference containers.
- **The packs are not migrated yet.** The published scenario packs keep their own image lists (and the environment
  variable one of them reads) until they adopt the lock's accepted-images call.
- **The `gatedtrain-agent` MCP server and operator skill text are not updated.** They do not yet tell the agent to quote
  the keeper mode, and still say that setup needs sudo.
- **The separate-user path could not be tested with a real second OS user in CI.** The tests run the keeper as the test
  user and inject the kernel's answer; the separate-user property is checked by hand on a host with a real keeper user.
- **What the same-user guarantee covers about the model under test.** A batch generator's model runs in a container
  without network access that is given the inputs only, never the labels. A per-item generator runs inside the keeper
  process, without that confinement; the signed text says so. Both are inside the user's account in same-user mode.
- **Batch packs need `--inference-image` in same-user mode too.** Without `setup keeper --inference-image sha256:...`
  (and a rootless Docker for the user) the keeper refuses a batch generator with AN-8; per-item packs run without it.
- **Version skew.** A 0.6.0 driver refuses a version 3 keeper report (AN-10), and a 0.6.0 `verify` fails with INTERNAL
  on a project made by this release: upgrade the clients (the driver, `verify`) before or together with the keeper. A
  new driver binds to a 0.6.0 keeper (the default requirement sends no argument), but `--require-keeper-mode
  separate-user` is refused against it ("keeper predates AN-28; upgrade it").
- **Upgrading an existing keeper needs a new setup.** A separate-user keeper's virtual environment is root-owned, so
  `gatedtrain setup keeper --mode separate-user` has to be run again for the new code; nothing upgrades it in place.
- **Unfinished legacy projects.** A project whose receipts state no keeper mode (made before this release) and that has
  no report now exits 1 with "mode unknown" on an offline `verify --fingerprint`; verify it with `--keeper` against the
  keeper, or finish it so that a report states the mode.
- **Legacy sealed sets take the current observation.** A set made before this release has no `mode_seen.json`, so its
  mode starts from what the keeper observes now. Do not move a same-user legacy state to a separate-user keeper: the
  set would be called separate-user though it was held by a keeper the user's account could read. Make a new project
  and take the data in again.

Rules: AN-27 to AN-33, AN-14 (extended), AN-12 (extended), IMG-1 to IMG-9.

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
