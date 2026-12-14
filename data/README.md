# Evidence dictionary

The study covers only the six post-reset camera blocks, in acquisition order R1–R6. The earlier testing and recovery sessions are outside this denominator. The original host times, full camera streams and serial feedback logs stay private. The six JPGs in the manuscript are selected stage snapshots. The camera labels refer to physical viewpoints.

| File | Meaning |
| --- | --- |
| Rn_top.txt and Rn_wrist.txt | One integer per captured frame in decode order. The unit is 100 ns from a common start for that block. This storage precision does not measure the accuracy of camera exposure times. |
| stages.csv | One row per nonempty feedback log. begin_ms and end_ms are times relative to the recording start. writes counts position writes. Peak speed converts the absolute raw channel by 360/4096. over10_samples counts rows in which at least one axis exceeds 10 deg/s. peak_temp is the highest raw reported temperature value, including transients. jaw_pos, jaw_load and shoulder_load come from the settled readback when present and otherwise from the last feedback. Load readings are device units. |
| release.csv | Consecutive-frame luma changes in R5. One row per camera frame in the 1119.7–1121.7 s window. Columns pct25, pct35 and pct45 give percentages above absolute-change thresholds after strided sampling. |
| edit.json | Counts and timing for the motion edit and a separate stationary check. These intervals differ. |
| results.json | Expected results from analysis/audit.py. Refers to the full pairing timeline including repeated frames. |

Stage labels combine original action names with relative time, so repeated labels must not be used as unique keys. Outcome groups are assigned from the recorded error string. Visual includes template shift, edge change, perimeter and background events. Timing/status includes stale feedback, stale video and a late-or-faulted condition. A combined voltage/temperature message does not identify which channel caused the interruption.

## Figure sources

| File under paper/figures | Block | Stage snapshot |
| --- | --- | --- |
| grasp.jpg | R4 | hold, overhead end |
| lift.jpg | R4 | high, last overhead end |
| before.jpg | R5 | release, overhead before |
| empty.jpg | R5 | release, wrist end |
| release.jpg | R5 | release, overhead end |
| final.jpg | R6 | fold_frame, wrist end |

## Reproduction

From the repository root, `python analysis/audit.py` requires Python 3.11+ and NumPy. The command has no robot dependencies and does not access a serial port. It computes the tables and peak times from this folder. Comparing steps in this analysis does not assess a new trial. The test script also checks consistency against the frozen results.

For a private re-export, point the scripts below to a local copy of the captured data and a **new** output directory outside this repository. The first path must contain the six original block folders, with the motion CSV in their parent. R5_DIR is the fifth block folder. release_trace.py also needs PyAV.

```sh
python analysis/extract.py PRIVATE_BLOCK_ROOT NEW_EXPORT_DIR
python analysis/release_trace.py R5_DIR NEW_EXPORT_DIR/release.csv
```

A fresh export requires the original media and metadata. Raw image and telemetry evidence cannot be recovered from the public summaries.
