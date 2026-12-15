Research scripts, included for reference and for the record of how the manuscript results
were produced. They are NOT needed for the tutorial, and some import packages that are not
in requirements.txt (SAM2, Cellpose, StarDist, matplotlib).

    prep_dataset.py         perceptual-hash de-duplication and specimen-series grouped folds
    train_semseg.py         binary segmenter baseline (connected components row of Table 3)
    train_semseg3.py        three-class (interior, boundary) segmenter used by the tool
    eval_oriented_ws.py     orientation-guided watershed sweep (Section 2.3 configuration)
    eval_watershed.py       untuned distance-transform watershed baseline
    run_detection_eval.py   SAM2 and hybrid semantic-to-SAM2 baselines
    baseline_cellpose.py    Cellpose zero-shot baseline
    baseline_stardist.py    StarDist zero-shot baseline
    twinseg_eval.py         object-level scoring (copied to ../twin_eval.py)
    twinseg_pipeline.py     dataset loading and SAM candidate utilities
    metrics_materials.py    materials metrics and agreement statistics (Section 3.3)
    metrics_merge.py        collinear fragment merge (optional post-processing)
    phaseE_cpu_timing.py    CPU timing (Section 3.6)
    twindetect.py           earlier version of the tool (superseded by ../twindetect.py)

The inference functions in ../twin_core.py were copied from train_semseg3.py,
eval_oriented_ws.py, metrics_materials.py and metrics_merge.py without numerical change.
