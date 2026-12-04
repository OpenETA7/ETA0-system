# Robot task profiles

Each `robotNN.json` binds the operator's task and its `task_file` to one host and robot-specific runtime configuration. The JSON records `robot_config_verified`; a task prompt alone is not evidence that motion is safe. The task text files are also mirrored to the Stage2 runner's `real/config/tasks/robotNN.txt` where that runtime repository is installed.

| Robot | Task profile | Runtime readiness |
| --- | --- | --- |
| 01 | Garment fold: place both cuffs near hem, fold lower half onto upper, fold left half to right | Last recorded task stopped after two physical actions when the five-turn DeepSeek review returned an incomplete response. Folding success is unconfirmed |
| 02 | Remove paper tube from post with left arm, transfer/reinstall with right arm | Last recorded task dispatched zero actions: the left-arm target failed Cartesian feasibility validation. No physical move was sent |
| 03 | Blue/red discs to left post, green disc to middle post | Last recorded task stopped after five physical actions when the five-turn DeepSeek review returned an incomplete response. Task success is unconfirmed |
| 04 | Put sweet potato then teal bone in plate, with right arm first | Last recorded run recorded 15 actions and 32 model calls; the task result is unconfirmed |
| 05 | Open top drawer, put pen inside, close drawer | Last recorded task stopped after two physical actions when the five-turn DeepSeek review returned an incomplete response. Drawer task success is unconfirmed |

As of 2026-12-04, none of the five physical task processes is running. The periodic-review retry fix is implemented locally and covered by tests; it must be deployed before restarting these tasks.

Do not dispatch a profile with `robot_config_verified: false`. Never copy camera extrinsics, arm bases, or CAN mappings from another robot to clear a blocker.
