# Sudoku Flow

Code for the article

> M. Lee, "Every Total Is Real and Every Home Is Fictional in Smart Meter Tables Generated From Bills and Feeder Loads," manuscript for the *IEEE Internet of Things Journal*, 2026.

Sudoku Flow generates a complete table of smart meter readings (homes x metering intervals) from its totals alone, which are the energy of each home per tariff block (bills) and the sum of all homes in each interval (feeder load). The generated table agrees with all totals in whole meter units, and all of its homes are fictional.

The package contains the code of the results in the article and its supplementary material. It does not contain data, trained networks, or results. All of them are obtained by the steps below. No pretrained network is needed, because all networks are trained from the input data.

## 1. Contents

| Path | Content |
|---|---|
| `sudoku/code` | preparation of the data, method, compared methods, main comparison, power flow |
| `sudoku_ext/code` | further studies of the article and the supplementary material |
| `paper` | tables of the supplementary material and figures of the article |
| `sudoku/guide.txt` | guidance weight of the article (0.3), chosen with London validation homes by `tune_guidance.py` |
| `requirements.txt` | versions of the Python packages |

The remaining folders are empty and receive the inputs and the results (Section 6). The scripts find each other by relative paths, so the names of the folders must not be changed.

Main files in `sudoku/code`:

- `core.py`: tariff blocks, interaction of a table (centering), matrix scaling to the totals, rounding along cycles
- `model.py`: transformer, training with flow matching, sampling with autoguidance
- `run_sudoku.py`: settings of the networks, training, generation of all tables, and evaluation of the main comparison
- `baselines.py`: compared methods, implemented from the descriptions in the respective papers (the code of their authors is not used)
- `metrics.py`, `attacks.py`: classifiers and privacy attacks
- `grid.py`: power flow on the IEEE European Low Voltage Test Feeder, checked against pandapower

## 2. Environment

Python 3.13 on Linux with a C++ compiler, which `torch.compile` needs. All computations run on the CPU, so the CPU build of PyTorch is sufficient.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Plan for about 16 GB of memory and 15 GB of disk space. With two CPU cores, training one network takes 15 to 30 minutes. The main comparison takes about 8 hours and the further studies about 7 hours.

## 3. Input data

Three public data sets are needed. Put the files into `sudoku/data` under the names in the last column.

| Data | Source | File at the source | Name in `sudoku/data` |
|---|---|---|---|
| London, electricity, half-hourly | Low Carbon London trial (UK Power Networks), in the reformatted copy <https://huggingface.co/datasets/eeJunCao/London_smart_meter> | `data/train-00000-of-00002.parquet`, `data/train-00001-of-00002.parquet` | `lcl0.parquet`, `lcl1.parquet` |
| Spain, electricity, hourly | GoiEner, <https://doi.org/10.5281/zenodo.7362094> | `imp-pre.tzst`, `metadata.csv` | `goi_pre.tzst`, `goi_meta.csv` |
| Denmark, district heating, hourly | <https://doi.org/10.5281/zenodo.6563114> (version 1.1.0) | the 3021 files in `01_Data/02_processed` | `heat/*.csv` |

The files are used as they are at the source. The scripts read the following fields:

- London: one row per home with `start` (time of the first reading, such as `2012-10-13 00-00-01`) and `target` (list of half-hourly readings in kWh)
- Spain: one CSV file per supply point in the archive with `timestamp` (end of the hour), `kWh`, and `imputed`, and from the metadata `user`, `cnae`, `self_consumption_type`, and `zip_code`
- Denmark: one CSV file per meter with `time_rounded` (UTC) and `energy_heat_kwh` (cumulative)

Then run the preparation:

```bash
cd sudoku/code
python3 heat_dl.py      # downloads only the Danish files that are needed (or unpack them into sudoku/data/heat)
python3 prep_lcl.py     # writes data/lcl.npz
python3 prep_goi.py     # writes data/goi_all.npz
python3 prep_heat.py    # writes data/heat_all.npz
python3 prep_split.py   # writes data/goi.npz and data/heat.npz
```

Each of the files `lcl.npz`, `goi.npz`, and `heat.npz` holds the readings `W` in whole meter units (homes x weeks x intervals), the homes for training, validation, and test (`tr`, `va`, `te`), the training and later weeks (`wk_tr`, `wk_te`), the meter unit, and the floor of the training readings in kWh.

## 4. Splits and conditions

The preparation and the scripts contain the following conditions of the article, so nothing has to be set by hand.

| | London (`lcl`) | Spain (`goi`) | Denmark (`heat`) |
|---|---|---|---|
| Homes for training / validation / test | 3692 / 256 / 768 | 4000 / 256 / 768 | 1757 / 256 / 768 |
| Training weeks | first 40 of 48 | first 40 of 46 | first 50 of 58 |
| Test weeks (position in the sequence of weeks) | 43, 45, 47 | 42, 45 | 52, 56 |
| Test neighborhoods of 32 homes | 72 | 48 | 48 |
| Tariff blocks | 3 | 3 | 1 |
| Meter unit | 1 Wh | 1 Wh | 10 Wh |

- The homes are divided at random with fixed seeds. For London, the division depends on the order of the homes in the two files of the source above.
- In each test week, the 768 test homes form the same 24 neighborhoods. The planning study uses 13 groups of 55 London test homes in the three test weeks.
- All networks have width 128, four blocks, and four heads, and are trained for 4000 steps with 64 homes per step. The tables are sampled in 32 steps with the guidance weight 0.3 (`SZ`, `STEPS`, and `S` in `run_sudoku.py`, `train` and `sample` in `model.py`).
- Each network is trained with the seeds 0, 1, and 2. The studies that refer to one trained model use seed 0.
- Classifiers and attackers are trained with half of the neighborhoods and tested with the other half, and the roles are then exchanged. Neighborhoods with the same homes always belong to the same half.
- The tables give the mean and the standard deviation (with n - 1) of the three seeds. The intervals for the classifiers come from 300 bootstrap samples of the 24 groups of homes, and the intervals of the planning study from 2000 bootstrap samples of the 13 groups of homes. `paper/collect.py` and `paper/make_tables.py` contain this aggregation.

`python3 verify.py` in `sudoku/code` prints the sizes of the splits and, after the main comparison, checks that all bills and feeder loads of the generated tables equal the known totals.

## 5. Run

Run the steps in this order. The two `run_all` scripts start the tasks in the order of their prerequisites and skip finished tasks, so they can be interrupted and started again.

```bash
# 1. networks and main comparison (London, Spain, Denmark; three trained networks each)
cd sudoku/code && python3 run_all_sudoku_experiments.py

# 2. further studies: ablations, attacks, robustness, planning study
cd ../../sudoku_ext/code && python3 run_all_ext.py        # "run_all_ext.py list" prints all commands

# 3. tables and figures
cd ../../paper
python3 collect.py        # data.json
python3 make_tables.py    # tables/S04_*.csv ... S24_*.csv, numbered as in the supplementary material
python3 fig_inputs.py     # fig_data.npz
python3 make_figures.py   # figures/fig1_method.pdf ... fig6_feeder.pdf
```

Step 1 also repeats the choice of the guidance weight and writes it to `sudoku/guide.txt`. To keep the value of the article in any case, start steps 1 and 2 with `GUIDE=0.3` in the environment.

Single steps can be run by hand, for example in `sudoku/code`:

```bash
. ./env.sh                                    # one thread per process
python3 check_core.py                         # numerical checks of scaling and rounding (needs data/lcl.npz)
python3 grid.py                               # impedances of the test feeder and check against pandapower
python3 run_sudoku.py train lcl 0 ours        # data set, seed, network (ours, free, log, nocross)
python3 run_sudoku.py gen lcl 0               # tables of all methods
python3 run_sudoku.py eval lcl 0              # classifiers and attacks
```

A short test without meaningful results is `STEPS=60 python3 run_sudoku.py train heat 9 ours`. The variable `STEPS` sets the number of training steps.

The tables of the supplementary material use the following studies. The studies of `ext.py`, `ext2.py`, `ext3.py`, and `reuse.py` are described at the top of each file.

| Table | Studies |
|---|---|
| S-IV to S-VII | `run_sudoku.py`; `reuse.py table`, `before`; `ext2.py season`, `cflow`; `ext3.py other` |
| S-VIII | `run_sudoku.py`; `reuse.py table`, `abl`; `ext2.py cflow` |
| S-IX | `run_sudoku.py`; `ext2.py season`, `cflow`, `multi` |
| S-X | `ext.py noise`; `ext2.py mixnoise` |
| S-XI | `ext.py coarse`; `ext3.py gcoarse`; `ext2.py month` |
| S-XII | `copy_test.py`; `ext2.py seasonx`, `mia2`; `ext3.py misc` |
| S-XIII | `reuse.py table`; `ext2.py seasonx`, `cextra` |
| S-XIV | `extra.py grid`; `ext.py calib`, `growth`; `fullgrid.py` (check with pandapower: `ppgrid.py`) |
| S-XV | `reuse.py boot`; `ext2.py seasonx`, `cextra`, `gboot`; `ext3.py gmany` |
| S-XVI | `run_sudoku.py`; `ext2.py cflow`; `ext3.py nctrain`, `other` |
| S-XVII | `reuse.py matched` |
| S-XVIII | `ext2.py season`; `ext3.py altcorr` |
| S-XIX | `ext3.py pooled` |
| S-XX | `ext3.py zipc`, `zipf` |
| S-XXI | `extra.py size`; `ext3.py size2` |
| S-XXII | `ext.py guide`; `ext3.py cguide`, `oguide` |
| S-XXIII | `ext2.py div`; `ext3.py misc` |
| S-XXIV | `ext3.py attack` |

The figures use the same results and, for Fig. 6, those of `voltage_map.py`. The classifier that also receives the totals (last test on the fit to the totals in Section S-VII) is `ext2.py ctx`. Some result files contain further quantities that the article does not report.

## 6. Where the results are written

| Path | Content |
|---|---|
| `sudoku/ckpt/<data>_<network>_<seed>.pt` | trained networks |
| `sudoku/samples/<data>_<seed>.npz` | tables of all methods in whole meter units; `+P` marks the table after the scaling to the totals and the rounding |
| `sudoku/res/main_<data>_<seed>.json` | main comparison |
| `sudoku_ext/samples`, `sudoku_ext/res` | tables and results of the further studies, named by study, data set, and seed |
| `sudoku/log`, `sudoku_ext/log` | output of each task; `done` holds the markers of finished tasks |
| `paper/tables`, `paper/figures` | tables (CSV) and figures (PDF) |

Names used in the files: `lcl` London, `goi` Spain, `heat` Denmark; `ours` Sudoku Flow, `laplace` Laplace noise, `zerosum` zero-sum noise, `micro` microaggregation, `indep` proportional split, `hotdeck` matched weeks, `joint` jointly matched weeks, `energydiff` calibrated flow, `smartmeterfm` bill-guided flow, `cflow` constrained flow, `pcfm` physics-constrained flow matching with its original projection. The matched weeks and the constrained flow of the article are those of `ext2.py season` and `ext2.py cflow`. In `paper/data.json`, `pcfm` denotes the constrained flow of the article.

Small differences from the printed values are possible with another processor or other library versions, because the training uses 16-bit floating point numbers and the boosted trees react to rounding in the last digit.

## 7. Sources and licenses of third-party material

- London: UK Power Networks, *SmartMeter Energy Consumption Data in London Households*, London Datastore, <https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households> (CC BY 4.0). The page of the reformatted copy does not state a license of its own.
- Spain: C. Quesada Granja, C. E. Borges Hernández, L. Astigarraga, and C. Merveille, *GoiEner smart meters data*, Zenodo, doi:10.5281/zenodo.7362094 (CC BY-SA).
- Denmark: M. Schaffer, T. Tvedebrink, and A. Marszal-Pomianowska, *Three years of hourly data from 3021 smart heat meters installed in Danish residential buildings*, Zenodo, doi:10.5281/zenodo.6563114 (CC BY 4.0).
- Test feeder: IEEE European Low Voltage Test Feeder, read from pandapower (BSD 3-Clause).
- Typeface of the printed figures: Inter Display (SIL Open Font License 1.1), not included. Without it, the figures use DejaVu Sans, which comes with Matplotlib.

The data are not part of this package and remain under the terms of their sources.
