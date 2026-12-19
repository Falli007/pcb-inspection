# Decisions

Newest last. Figures quoted here come from `reports/audit_pcb1.json` and `reports/splits_pcb1.json`
unless marked "exploratory", which means a one-off check whose output was not saved.

## Phase 1: data and splits

**1. The download is verified against the S3 ETag.** The publisher lists no checksum. The ETag of a
multipart upload is an MD5 of the part MD5s, so it can be rebuilt once the part size is known. A
part size of 17,179,870 bytes reproduces it exactly. This proves the file matches what Amazon
serves, not that Amazon's copy is the original.

**2. Only the four boards are unpacked.** The archive also holds eight unrelated products.

**3. Boards with several faults form one "mixed" stratum.** Some combinations occur once and cannot
be stratified. The full label is kept in `fault_types` for the per-fault breakdown.

**4. Normal boards are split 60/20/20, faulty ones 0/40/60.** A 1% fault rate makes the false alarm
rate drive cost, so validation and test get a generous share of normals. The price is fewer training
images.

**5. Near-duplicates are found by fine texture, not layout.** A fixed camera makes all photos look
alike, so ordinary perceptual hashing would either miss duplicates or flag everything. The score is
the peak correlation of high-passed images, allowing a 10% shift and a 180 degree turn. In an
exploratory run over all four boards, six pairs scored 0.977 or more and nothing else scored
above 0.91. The threshold of 0.94 sits in that gap. No labels were used to set it.

**6. Known gap: the same physical board photographed twice.** The detector finds repeated shots, not
repeated boards. VisA does not identify individual boards, so a board could appear in both training
and test after being picked up and put down. This could flatter the results and cannot be ruled out.

**7. Photo orientation is a shortcut and must be neutralised.** In pcb1, 95% of faulty boards are
photographed one way up, against 21% of normal ones. Orientation alone gives an AUROC of 0.868.
Background colour also differs. A model could score well without seeing a fault. So:

- normals are stratified by way up, so each split has the same mix;
- Phase 2 will turn every board the same way up before the model sees it;
- results will also be reported within one orientation, where this shortcut cannot help;
- every model will be compared with the shortcut scores as well as with the baseline.

Turning the image does not turn the light source, so some cue may survive. The within-orientation
result is the check on that.

**8. Orientation is estimated without labels.** Photos are compared with a running template and its
180 degree turn. In an exploratory look at the 72 least certain pcb1 images, one was wrong.

**9. Lighting differs by class in pcb2.** In an exploratory run, background brightness alone gave an
AUROC of 0.77. This needs the same treatment when pcb2 is added.
