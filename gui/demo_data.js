/* Generated: pre-computed sample results (outputs/demo) and the expected values of the
   reproduction runs, so that the page works without the engine. */
window.TD_DEMO = {
 "samples": {
  "H02.jpg": {
   "what": "Sputtered Ni-23.8 at.% Cr thin film, BF STEM",
   "overlay": "outputs/demo/H02_overlay.jpg",
   "n_twins": 9,
   "area_fraction": 0.16995978355407715,
   "mean_thickness": 130.67083997769996,
   "median_thickness": 132.5457837346413,
   "spacing": 186.9997681592406,
   "orientation_deg": 69.10260204180655,
   "px_per_nm": null,
   "scale_bar_nm": null
  },
  "H08.jpg": {
   "what": "Sputtered Ni-23.8 at.% Cr thin film, DF STEM",
   "overlay": "outputs/demo/H08_overlay.jpg",
   "n_twins": 7,
   "area_fraction": 0.21550583839416504,
   "mean_thickness": 186.64762234174984,
   "median_thickness": 169.20567090223906,
   "spacing": 308.45908516855684,
   "orientation_deg": 69.79936341842324,
   "px_per_nm": null,
   "scale_bar_nm": null
  },
  "H10.jpg": {
   "what": "Inconel 725, as sputtered, BF/DF STEM",
   "overlay": "outputs/demo/H10_overlay.jpg",
   "n_twins": 15,
   "area_fraction": 0.35609912872314453,
   "mean_thickness": 64.7335665559432,
   "median_thickness": 51.04065087581418,
   "spacing": 40.72103758911766,
   "orientation_deg": -88.91600128461967,
   "px_per_nm": 2.44,
   "scale_bar_nm": 100
  },
  "H17.jpg": {
   "what": "Inconel 725, heat treated, BF/DF STEM",
   "overlay": "outputs/demo/H17_overlay.jpg",
   "n_twins": 5,
   "area_fraction": 0.09796619415283203,
   "mean_thickness": 67.62710849719996,
   "median_thickness": 69.91519518810716,
   "spacing": 54.21228094010438,
   "orientation_deg": 85.01137213544689,
   "px_per_nm": 1.2,
   "scale_bar_nm": 200
  },
  "H20.jpg": {
   "what": "CuNi alloy film, HAADF-STEM",
   "overlay": "outputs/demo/H20_overlay.jpg",
   "n_twins": 13,
   "area_fraction": 0.5193986892700195,
   "mean_thickness": 103.33067839136939,
   "median_thickness": 102.20761748056715,
   "spacing": 77.5217758435393,
   "orientation_deg": 83.94582056047774,
   "px_per_nm": 1.74,
   "scale_bar_nm": 100
  },
  "H24.jpg": {
   "what": "CuNi(Al) alloy film, TEM",
   "overlay": "outputs/demo/H24_overlay.jpg",
   "n_twins": 11,
   "area_fraction": 0.6319284439086914,
   "mean_thickness": 131.80172951508155,
   "median_thickness": 135.7296723869173,
   "spacing": 115.1393905777104,
   "orientation_deg": -73.35041019690561,
   "px_per_nm": 0.99,
   "scale_bar_nm": 200
  }
 },
 "expected": {
  "reproduce_per_fold": {
   "0": {
    "tp": 28,
    "fp": 258,
    "fn": 31,
    "f1": 0.1623
   },
   "1": {
    "tp": 8,
    "fp": 32,
    "fn": 6,
    "f1": 0.2963
   },
   "2": {
    "tp": 32,
    "fp": 63,
    "fn": 27,
    "f1": 0.4156
   },
   "3": {
    "tp": 33,
    "fp": 71,
    "fn": 26,
    "f1": 0.4049
   },
   "4": {
    "tp": 0,
    "fp": 17,
    "fn": 9,
    "f1": 0.0
   }
  },
  "measure_per_group": [
   {
    "group": "Inconel 725, as sputtered",
    "source": "manual",
    "columns": 74,
    "width_median": 26.8499
   },
   {
    "group": "Inconel 725, as sputtered",
    "source": "automated",
    "columns": 135,
    "width_median": 25.7906
   },
   {
    "group": "Inconel 725, as sputtered",
    "source": "automated+merge",
    "columns": 90,
    "width_median": 28.2675
   },
   {
    "group": "Inconel 725, heat treated",
    "source": "manual",
    "columns": 33,
    "width_median": 54.4393
   },
   {
    "group": "Inconel 725, heat treated",
    "source": "automated",
    "columns": 44,
    "width_median": 39.0726
   },
   {
    "group": "Inconel 725, heat treated",
    "source": "automated+merge",
    "columns": 35,
    "width_median": 49.3469
   },
   {
    "group": "CuNi(Al) films",
    "source": "manual",
    "columns": 41,
    "width_median": 51.3535
   },
   {
    "group": "CuNi(Al) films",
    "source": "automated",
    "columns": 128,
    "width_median": 23.8344
   },
   {
    "group": "CuNi(Al) films",
    "source": "automated+merge",
    "columns": 85,
    "width_median": 32.1758
   },
   {
    "group": "Sputtered Ni-23.8 at.% Cr film (no scale bar, in pixels)",
    "source": "manual",
    "columns": 52,
    "width_median": 129.3565
   },
   {
    "group": "Sputtered Ni-23.8 at.% Cr film (no scale bar, in pixels)",
    "source": "automated",
    "columns": 233,
    "width_median": 77.7864
   },
   {
    "group": "Sputtered Ni-23.8 at.% Cr film (no scale bar, in pixels)",
    "source": "automated+merge",
    "columns": 150,
    "width_median": 97.8424
   }
  ]
 }
};
