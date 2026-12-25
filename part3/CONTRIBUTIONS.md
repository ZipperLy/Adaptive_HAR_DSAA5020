# Part 3 contribution record

**Contributor:** Yufei Sun, GitHub [`yufeisun-ai`](https://github.com/yufeisun-ai).

The confirmed team division assigns Part 1 (preprocessing, physical/diffusion augmentation and abnormal data) to Zhipeng Lai, Part 2 (multi-exit LiteAttCNN training and Group Dropout work) to Jianle Gan, and Part 3 (adaptive inference and final controlled evaluation) to Yufei Sun. No workload percentages or unperformed experiments are attributed.

Yufei Sun's Part 3 submission includes the shared-weight, true conditional stage adapter; confidence and observable-quality rules; model-MAC and latency accounting; validation-constrained search and frozen policies; paired E1–E9 execution; metric aggregation/plots; and software acceptance/reproduction documentation. The network architecture/checkpoints and data generation remain the other contributors' work, with upstream attribution preserved in `NOTICE.md` and `vendor/efficienthar-lite/LICENSE`.

This integration imports the accepted `AdaptiveHAR_Part3_Final.zip` artifacts. It only adapts packaging/paths for this repository, stores full search records in lossless gzip form, and retains the necessary result summaries while leaving bulky raw routes in the full delivery. It adds no training, threshold selection or test-set inference and does not alter historical results. Exact source/delivery hashes and storage differences are recorded in `provenance/`.

The branch was prepared as `part3-final` from the latest checked `origin/main` (`5167d19e0c5fa2b9b736df2f6157e64f7ceb20ce`). Its local author/committer configuration is Yufei Sun with the GitHub account's noreply address. No commit, push or merge is implied by this document; those actions require the subsequent confirmed submission step.
