# Progress

Resume here. The full brief is in `BRIEF.md` (local only, not committed). Reasons for choices are in
`DECISIONS.md`.

## Where things stand

Phase 1 is complete for pcb1. Next is Phase 2, which must run **natively on the Mac**. Phase 1 was
run in a Linux virtual machine on the Mac, which has no access to MPS and only 3 GB of memory.

## Machine

- [x] Apple silicon (arm64), about 130 GB of disk free
- [ ] Chip and RAM: not visible from the virtual machine. Run
      `sysctl -n machdep.cpu.brand_string hw.memsize` first and size Phase 2 to fit
- [ ] Confirm `uv sync` and `uv run pytest` pass natively on macOS

## Phase 1: data and splits

- [x] Download script: resumes, checks size and checksum, unpacks safely
- [x] Loader written after inspecting the real files
- [x] Audit: counts, sizes, fault types, masks, corrupt files, duplicates, shortcuts
- [x] Seeded, stratified, group-aware splits for pcb1
- [x] Tests, including a fresh duplicate search across the real splits
- [x] Development notebook, executed with outputs
- [ ] pcb2, pcb3 and pcb4, once pcb1 works end to end

## Phase 2: models

- [ ] Check licences of anomalib and of each set of pretrained weights
- [ ] Preprocessing that turns every board the same way up, with tests
- [ ] Metrics: image AUROC, AP, pixel AUROC, AUPRO, bootstrap intervals
- [ ] Baseline: pretrained features with nearest-neighbour distance
- [ ] PatchCore
- [ ] EfficientAD. Time a short run first and give an estimate. Must be resumable
- [ ] Results within one orientation, and against the shortcut scores
- [ ] Breakdown by fault type, gallery of misses and false alarms

## Phase 3: decisions by cost

- [ ] Cost config, two thresholds from validation
- [ ] Test results per 1,000 boards at a 1% fault rate, sensitivity to costs and fault rate

## Phase 4: speed

- [ ] ONNX export and parity test
- [ ] Latency, throughput, memory and size, measured natively on the Mac

## Phase 5: robustness and drift

- [ ] Corruption sweep and stated operating range
- [ ] Batch drift check and its false alarm rate

## Phase 6: product

- [ ] API, review screen, SQLite store
- [ ] Retraining with promotion and rollback
- [ ] Dockerfile, GitHub Actions on the synthetic fixture

## Phase 7: write-up

- [ ] README, model card, single commands for setup and demo

## Phase 8: own photos

- [ ] Photo guide, import and evaluation script, then stop

## Rules to remember

- Follow the commit and push rules in `BRIEF.md`.
- Every README number comes from a saved results file.
- Test data is for final evaluation only.
