# Is a Colorized Historical Photograph Closer to Its Recorded Color Than a Gray One?

Code, photograph lists, checksums, and result tables for the paper

> *Is a Colorized Historical Photograph Closer to Its Recorded Color Than a Gray One? Film Response, Color Strength, and Calibration* (manuscript, 2026).

The study compares six public colorization models with the plain gray photograph, using photographs whose colors were recorded at the time: the Prokudin-Gorskii negatives and the FSA/OWI color photographs of the Library of Congress. It proposes no new colorizer.

## Contents

| Folder | What it holds |
|---|---|
| `code/colortrust_pilot2_v0.2.1` | Second pilot study; trains the error predictor on COCO photographs |
| `code/colortrust_main_v1.0` | Main run (hypotheses H1 to H4) |
| `code/colortrust_extra_v1.0` | Follow-up run (H5 to H9 in the paper; E1 to E5 in the code) |
| `posthoc/` | Checks and analyses made after the results had been seen, including Table 5 |
| `photograph_lists/` | Identifiers of all photographs with collection and role (File S1) |
| `records/` | Settings, hypotheses, photograph lists, and SHA-256 checksums fixed before each run |
| `results/` | Result tables of the two runs and of the post hoc analyses |

The code of the main and follow-up runs is published exactly as it was run: `python records/check_code.py` compares every file with the recorded checksums. For this reason, the messages that the programs print, and the reports that they write, are still in Korean. Code comments are in English.

## Where each result comes from

| In the paper | File |
|---|---|
| Table 3, Table S2 | `results/main/table1_colorized_vs_grey.csv`, `results/followup/extra1_strength.csv` |
| H1 to H4 | `results/main/summary.json` |
| H3, Section 4.4 | `results/main/table2_most_reliable_third.csv` |
| Table 4, Figure 3, H5 to H9 | `results/followup/extra1_strength.csv`, `results/followup/extra_summary.json` |
| Table 5 and sensitivity checks | `results/posthoc/posthoc.csv` |
| Table 6, Table S5 | `results/main/table3_calibration.csv`, `results/followup/extra2_weighted_calibration.csv` |
| Figure 5, Table S6 | `results/main/table4_number_of_photos.csv` |
| Section 4.6, Table S7 | `results/main/table5_film_and_ageing.csv` |
| Table S3 | `results/main/table6_sensitivity.csv` |
| Section 4.1 | `results/main/reference_error.csv`, `results/main/quality_prok.csv` |

File names in the code: `ddc` DDColor, `cic` Zhang et al. 2016, `sig` Zhang et al. 2017, `deo` DeOldify, `sd` Stable Diffusion 1.5 with a brightness ControlNet, `flux` FLUX.2 [klein] 4B; `pan`, `ortho`, `blue` for panchromatic, orthochromatic, and blue-sensitive input.

## Running the experiments again

Tested on Windows with Python, PyTorch 2.5.1, and an NVIDIA RTX 4080; about 100 GB of disk space is needed. Keep the three folders in `code/` side by side.

1. `colortrust_pilot2_v0.2.1`: `1_setup_windows.bat`, then `2_run_windows.bat`. This trains the error predictor (`work/predictor.pt`).
   To reproduce the paper exactly, use the published predictor instead (see below).
2. `colortrust_main_v1.0`: `1_setup_windows.bat`, `2_prepare_windows.bat`, `3_run_windows.bat`.
3. `colortrust_extra_v1.0`: `run_extra_windows.bat`.

The programs download the photographs from the Library of Congress and COCO and the model weights from their publishers. Some downloads can fail or change over time; the identifiers in `photograph_lists/` say which photographs were used. The 10,000 COCO val2014 images of the method comparison are not listed there; `1_prepare.py` draws them with a fixed seed.

A quick test of the whole chain on synthetic pictures, without a GPU: `python tests/smoke_test.py` in the main package.

## Large files

These files are too large for this repository and are archived separately: **[archive DOI to be added]**.

| File | Content |
|---|---|
| `error_predictor.pt` | Trained error predictor (SHA-256 `8ebf836cf5190afe60d53f0bd8f779de0e99395c4bfa0f426083cb4f8385b34a`) |
| `colortrust_main_results.zip`, `colortrust_extra_results.zip` | Per-photograph curves and arrays |
| `colortrust_main_maps_prok.zip`, `colortrust_main_maps_fsa.zip`, `colortrust_extra_maps.zip` | 64 × 64 color maps of the recorded and predicted colors |

With them, the main results can be recomputed in seconds without a GPU and without the photographs:

```
pip install numpy scipy
python posthoc/posthoc_analysis.py --data DATA --out results/posthoc
```

The script explains how to arrange the folder `DATA`. It works on 64 × 64 maps, whereas the runs used 128 × 128 maps, so single values can differ from the paper by about 0.1 points.

## Photographs, models, and rights

No photographs and no third-party model weights are distributed here. The historical photographs are held by the [Library of Congress, Prints and Photographs Division](https://www.loc.gov/pictures/) (Prokudin-Gorskii Collection; Farm Security Administration/Office of War Information Color Photographs); please check its rights information before reuse. COCO images and all model weights remain under the terms of their publishers.

The code in this repository is released under the MIT License.

## Use of generative AI

Claude (Anthropic) was used to write the code in this repository. The authors reviewed the code and the results and are responsible for them.

## Citation

To be added on publication.
