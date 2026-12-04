# Native Piper backend

Piper now implements the same `Benchmark` operations consumed by `harness.run()`:
observe, validate_action, execute and success. `robot_adapters.create_adapter`
registers `libero` and `piper`. `eta0_run.py --backend piper` selects this backend;
the existing LIBERO default remains unchanged.

## Architecture

`eta0_run -> piper_run configuration -> run_request -> harness.run -> PiperAdapter`

There is no subprocess inference worker or nested RealK3Rollout.run. A single
adapter instance lives for the whole request. Startup/ready preparation happens
once; later attempts observe the current physical state without resetting or
homing. The original request retry policy is retained: default two attempts,
continuation only on action/call/time budget exhaustion, with fresh upper-model
observation and previous-attempt summary. Unknown hardware exceptions terminate. A recovered target rejection returns execution
feedback to the same native attempt; it never replays the command automatically.
Upper clarify/rewrite/retrieve, verified demo and skill libraries, shared upper
budgets, and native history compaction use the existing ETA0 implementations.
The Piper CLI exposes request and base modes; legacy plan/judge/teacher presets
and GUI Gate are not yet exposed for Piper.

The adapter delegates calibrated capture, geometry queries and SDK control to the
clean Stage2 hardware checkout at `21b6f4a253a08ab1eb001d24fd0d721cbe687c51`.
The hardware facade reuses tested methods but does NOT call the old constructor
(which created a model client), inference loop, history manager or task executor.
Task-specific automatic release/return and dropping the right-wrist view are not
used. All three views remain present. Moves go directly to the coordinated SDK
backend after both arms pass validation.

`harness.Observation` now has optional additional RGB views, policy content and
planning constraints. Existing two-camera consumers are backward compatible.
`QueryResult` permits calibrated multimodal receipts through the same loop.
Both upper and lower receive current constraints; lower receives them on every
request before native token accounting/compaction. No prior task coordinates or
failed-pose examples are injected. No new pose-check model tool was introduced.

## Robot04 deployment

Deployed directory: `/home/fnlp/sxli/OpenETA-piper-native-20261202`.
Runtime: `/home/fnlp/sxli/Stage2-piper-eta0/.venv/bin/python`.
Use the deployment's `configs/piper_robot04.json`. It retains the existing
calibration but resolves depth USB paths against RGB camera serials and their
physical USB hub: ego 036B -> 3-4.4, left 02S6 -> 3-3.4, right 02N2 -> 3-2.4
(as checked on 2026-12-02). The old tracked configuration is untouched.

```bash
python eta0_run.py --backend piper \
  --source /home/fnlp/sxli/Stage2-piper-eta0 \
  --config configs/piper_robot04.json \
  --task 'Your task instruction' --output /tmp/new-piper-request \
  --preflight-only
```

Preflight requires no model credentials, captures current RGB-D and arm state,
and cannot be combined with --execute. For model execution, use the existing
ETA0_BASE_URL/ETA0_MODEL/ETA0_KEY_FILE configuration or --executor-client JSON.
Use --upper-config with the existing DeepSeek profile for the upper model:

```bash
python eta0_run.py --backend piper \
  --source /home/fnlp/sxli/Stage2-piper-eta0 \
  --config configs/piper_robot04.json \
  --task 'Your task instruction' --output /absolute/new-request \
  --upper-config /home/fnlp/.config/kimi-k3/deepseek-fallback.json \
  --no-clarify --rewrite
```

This defaults to dry-run physical execution. After the normal hardware preflight,
--execute enables motors, startup ready pose and actual actions. --mode base
runs 27B alone. --stop-file uses a cooperative stop file (default OUTPUT/STOP).
ETA0_SELECTION_REVIEW=1 retains external selected-point supervision, with pending
receipts in OUTPUT/hardware/selection-supervision. A reviewer must respond;
the adapter never auto-approves. Video recording remains an external service.

Physical completion has no native oracle: success remains false/unconfirmed,
and model finish is recorded as model_finish. This is a backend capability,
not a reason to change request retry rules. The internal IK gate rejects an
unverified pair before either arm is dispatched, but endpoint feasibility does
not certify collision-free paths or firmware acceptance. Robot04 validation and model
context use device limits, including J6 +/-170 degrees.

## Verification

Offline tests cover two-attempt continuation using one initialized adapter,
fresh three-view upper input, no dispatch on invalid poses, no retry after a
unrecognized physical exception, multimodal query receipt and stop-before-initialization.
The existing LIBERO/request tests remain passing. Robot04 read-only preflight and
native-loop RGB-D/query checks are recorded under /tmp/eta0-native-*. Physical
rollouts and their execution receipts are in the deployment outputs directory.


## Recovered controller target rejection

Only `TargetRejectedDuringMotion` is converted into a recoverable execution
receipt. Both arms must have advancing, fresh, enabled, fault-free and stationary
feedback; every rejected arm must have a successful non-power-reset recovery.
Failed recovery, stale/frozen feedback, continuing motion, cancellation and
unknown exceptions terminate rather than ask the policy for another motion.

The receipt preserves the failed action, exact SDK flange command, successful
arm results, actual TCP/joint states and pre-dispatch IK findings. Closed-form
branch enumeration reports limit violations or model-valid endpoint solutions;
singular cases are explicitly indeterminate. A controller rejection is never
presented as proof that all IK solutions are impossible. Model-valid solutions
remain diagnostics, not commands or firmware/path guarantees.

The native harness records the interrupted dispatch (`action_completed=false`),
then captures fresh observations before calling the lower model again within
the existing attempt/budget. No new tool, upper-model handoff or task reset is
introduced. Native action budget counts this dispatch even though the complete
requested action was not achieved. Right/left partial results must not be lost.

Regression tests cover feedback delivery and fresh observation IDs before the
next decision, no automatic target replay, and fatal recovery cases. The real
ETA0 probe in `diagnostics/recovery-model-probe-20261202.json` replayed the last
controller rejection with fresh camera/state inputs and no physical dispatch:
the model requested a new left-object bbox using the fresh observation ID.
This validates feedback ingestion, not successful physical recovery of the task.

## Model roles and periodic review

The physical Piper entrypoint requires ETA0-27B (`eta0-system-fullmix-2500`) as
executor and DeepSeek (`deepseek-v4.1-flash-1017`) as upper model. Both requested
and returned model identities are checked; a mismatch aborts before dispatch.
`model_roles.json` records roles and budgets without credentials.

For the four robot tasks, use `--max-calls 80 --max-attempts 1 --max-tokens 32768
--review-every 5 --max-upper-calls 24 --upper-seconds 1800`. Each review reads
completed call outputs, rejections and measured execution receipts together with
the available three views. Corrections enter the next ETA0 decision; stop or an
invalid/incomplete supervisor response prevents the next dispatch. Preparation
and periodic reviews share upper call/time budgets. Incomplete lower reasoning
is kept only in the audit, never replayed to ETA0 or the supervisor.

The native camera plugin reads the existing paired RGB-D service. The calibration
bridge retains previously accepted per-arm transforms and checks serial, base,
units, rotation and rigid-transform validity. Provisional/transfer acceptance is
recorded separately from physical validation and passed to both models. It does
not change numerical calibration or assert that transferred geometry was newly
measured. The pinned hardware checkout remains clean.
