# Mission update 1: smaller MMLU and SmallMath for cap and caprot (user, 2026-12-05)

Applies to `sweep/mission_capability_capped.md`. Base runs are unchanged: let `smallmath_base` finish both epochs.

1. **MMLU, rows cap and caprot:** a fixed random subset of **3,000** questions from the 13,937 in `mmlu_base` (Python `random.Random(0).sample` over the sorted sample ids). Save the id list to `box_report/capability_capped/mmlu_subset_ids.json` and upload it with the report. Run cap and caprot on exactly those ids. Compare them with base **on the same 3,000 ids** (paired McNemar). Also report base's full-set 89.9% for reference.
2. **SmallMath, rows cap and caprot:** **1 epoch** (600 problems) instead of 2. Compare them with base's **epoch 1** (paired, as in the mission). Also report base's 2-epoch number for reference.
3. **Unchanged:** GSM8K, IFEval, all 120 SWE-bench strat120 instances per row, the calibration (including its 20 base rollouts per eval), the cap-share measurement, the reading thresholds and the order of the steps.

Why: the comparison is paired, so 3,000 MMLU questions give about ±0.5 point on the difference and 600 SmallMath problems about ±2 points. That is enough for the −3-point threshold and saves roughly 8 h. SWE-bench is kept at full size because at 120 tasks it is already the least precise eval.

Log this update in `LOG.md` when you apply it.
