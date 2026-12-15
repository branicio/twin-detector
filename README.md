# twin-detector

Boundary-aware deep learning tool that measures nanotwinned columns in cross-sectional
electron micrographs: number, width, spacing and direction of the columns and the
nanotwinned area fraction, in nanometers when the micrograph carries a scale bar.
Companion to the article "On-Demand Quantification of Nanotwinned Microstructures in
Electron Micrographs: A Boundary-Aware Deep Learning Tool for Ni-Based Superalloys and
Beyond" (Yazdani et al., Materials Characterization, 2026, 117547,
https://doi.org/10.1016/j.matchar.2026.117547).

The release v1.0.0 is archived at Zenodo, together with the model weights and the
leakage demonstration: https://doi.org/10.5281/zenodo.25218113

The tool measures the columns that contain the twins, not the individual nanotwins
inside them; it does not report twin thickness.

How far each output can be trusted (manuscript Sections 3.3 and 3.6): the column
orientation and the nanotwinned area fraction are reliable; the column width requires
caution, being underestimated for wide columns; the number, density and spacing of the
columns are indicative only.

Step-by-step instructions, expected outputs and troubleshooting are in the tutorial
(docs/Tutorial.pdf).

## Model weights

The five models (126 MB each) exceed the file size limit of a git repository and are
therefore attached to the release v1.0.0:
https://github.com/branicio/twin-detector/releases/tag/v1.0.0

The same files are part of the Zenodo record (https://doi.org/10.5281/zenodo.25218113).

The five files t3d-v2-f0.pt to t3d-v2-f4.pt are placed in models/ before the first run,
either from the release page in a browser or from the package folder with

    gh release download v1.0.0 --repo branicio/twin-detector --pattern "t3d-v2-f*.pt" --dir models

or, without the GitHub CLI,

    for k in 0 1 2 3 4; do
      curl -L -o models/t3d-v2-f$k.pt https://github.com/branicio/twin-detector/releases/download/v1.0.0/t3d-v2-f$k.pt
    done

The SHA-256 checksums of the five files are listed in models/SHA256SUMS
(check: cd models, then shasum -a 256 -c SHA256SUMS). The tool stops with a message
naming any missing model.

## Graphical interface (recommended)

    macOS     double-click Start-TwinDetector.command (first time: right-click, Open)
    Windows   double-click Start-TwinDetector.bat
    Linux     bash Start-TwinDetector.command

The first start installs the Python packages into .venv (about 2.5 GB, once); the
interface then opens in the browser at http://127.0.0.1:8765 and runs on this
computer only. TwinDetector.html can also be opened directly to browse the sample
results and the guide without installing anything.

## Command line

    python3 -m venv .venv              (Python 3.9 to 3.14; Windows: py -3 -m venv .venv)
    source .venv/bin/activate          (Windows: .venv\Scripts\activate)
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    python twindetect.py sample_images --out outputs/demo
    python reproduce_inhouse.py --out outputs/inhouse_eval
    python measure_inhouse.py --out outputs/inhouse_measure

## Contents

    TwinDetector.html      graphical interface (opens in any browser)
    Start-TwinDetector.*   launchers: install on first use, then start the interface
    twin_gui.py            local server behind the interface (this computer only)
    gui/                   style, script and sample data of the interface
    twindetect.py          command-line tool: micrograph in, segmented columns and
                           measurements out (no ground truth needed)
    twin_core.py           the pipeline in one file (model, orientation-guided
                           watershed, measurements), copied from the research code
    twin_eval.py           object-level scoring (precision, recall, F1, AP50, IoU)
    reproduce_inhouse.py   held-out evaluation of the five fold models on the 24
                           in-house micrographs
    measure_inhouse.py     measurement study (Table 2 and Supplementary Table S4):
                           manual versus automated counts, widths, area fractions
    models/                five fold models t3d-v2-f0.pt to t3d-v2-f4.pt (126 MB each,
                           weights stored in half precision, computed in float32),
                           downloaded from the release; model card and checksums
    sample_images/         six micrographs for the quick start (H02, H08, H10, H17,
                           H20, H24)
    data/                  the 24 in-house micrographs H01.jpg to H24.jpg, manual
                           annotations (COCO format), the fold assignment and
                           inhouse_metadata.json (specimen, imaging mode, scale-bar
                           calibration and, for H01 to H09, the pixel size of the
                           acquisition files); identifiers as in Supplementary Table S3
    outputs/               pre-computed results (demo, inhouse_eval, inhouse_measure);
                           the interface writes to outputs/gui
    research_code/         the research scripts (training, baselines, sweeps);
                           reference only, not needed for the tutorial
    leakage_demo/          data leakage demonstration of Section 3.5: scripts, split
                           lists of the leaky and parent-level protocols, results
    docs/                  the tutorial (Tutorial.pdf)
    requirements.txt       Python dependencies: exact versions on Python 3.9 to 3.12,
                           current releases on 3.13 and 3.14 (pip picks the set
                           automatically; Intel Macs need Python 3.9 to 3.12)
    LICENSE                MIT (source code)
    LICENSE-DATA           CC-BY-4.0 (micrographs, annotations, weights)
    CITATION.cff           how to cite

Note on words: the command-line tool and its CSV/JSON files use "lamella" and
"thickness" for what the manuscript and the interface call a column and its width.
