Result files, one group per research question. Dataset keys are `r1`..`r7`
(`r1`..`r4` for ImageNet), matching S/I/C/M numbering in Table 1; an `"id"`
field gives the paper's label for cross-reference.

- `rq1_<dataset>.json`: precondition match. `test` is held-out GTC accuracy
  (not present for ImageNet, which has no GTC); `gen` is L_R's per-run match
  percentage (list of lists, one list per requirement); `gen_human`/`flux`
  are L_R^H (CelebA-HQ only) and the pretrained Flux baseline, where
  available. All four datasets are now complete at 7/7 (4/4 for ImageNet)
  requirements, filled in from the lab's internal `rq1_plot.py` analysis
  script's `train_M`/`train_C`/`train_S`/`gen_I` arrays (not part of this
  repo). `rq1_celeba.json`'s `gen` key was corrected:
  it previously held the human-label arm's data under the name `gen` (now
  moved to `gen_human`), and the real VQA-label L_R data was added as `gen`.
  `rq1_<dataset>_fulldata.json` holds the underlying per-image decisions.
  `rq1_mnist.json` additionally carries `gen_fulldata`/`gen_fullreq`, the
  ablation's L_all data (see `ablation.py`); `gen_fullreq` is still only 6/7
  requirements, no M7 data was found for that third ablation variant.
- `training_set_sizes.json`: |D_p| of every requirement (Table 3.4 of the
  SaFeDNN dissertation), restricted to the 4 datasets/25 requirements this
  paper covers (the dissertation also covers RRAV and AI4MARS, out of scope
  here).
- `rq2_<dataset>.json`: mean KID of generated images vs. Flux and L_R
  (`kid_lora_human` too for CelebA-HQ); matches Table 2. The `*_rq2.txt`/
  `.out` files are the raw KID computation logs this was transcribed from
  and cross-checked against.
- `rq3_<dataset>.json`: JS divergence over all glossary terms (with the
  resampling noise floor, in units of 1e-4) and over terms the precondition
  does not name; matches Tables 3 and 4. Each requirement's `js_all_terms`
  now also carries `js_distance` (the square root of the divergence),
  transcribed from Table 4.2 of the dissertation and cross-checked against
  the divergence values already here. Each requirement also now carries
  `js_divergence_ci_vs_flux` (`difference`, `ci_95`, `closer_to_dp`): the
  95% bootstrap interval of the JS-divergence difference between Flux and
  L_R, transcribed from Appendix Table 1 of the dissertation ("Bootstrap
  Intervals of the JS Divergence Difference") and cross-checked against the
  paper's own narrative count (22 requirements favor L_R, I2 favors Flux,
  C3/C4 not separated). The `*_rq3.txt`/`.out` files are the raw per-term
  computation logs.
- `<dataset>_r<n>_passrate.txt`: per-run pass rate logs behind RQ4 (fault
  detection); `_deephyperion`/`_imagetransform` suffixes are the MNIST
  baseline comparison logs.
- `rq4_manual_study.json`: the manual study of the 11 cases with a pass rate
  below 90% (precondition match pmp, 95% Wilson interval, false-positive
  rate); matches Table 5.
- `rq5_imagenet.json`: classes each of the three ImageNet LCs predicted most
  often for its failing tests; matches Table 6.
- `rq6_mnist.json`: valid/failing test counts and KID of the failing tests
  for L_R, DeepHyperion-CS and Image Transform; matches Table 7.

Files carrying a `_source` key were transcribed directly from the paper's
tables rather than produced by rerunning the pipeline in this environment.
