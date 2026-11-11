# Benchmarks

How close SynthRoute's models come to real data, measured against bounds that say what each number means. Nothing here compares against any other library: the clean-room rules rule that out.

These results come from one training seed on one machine, an Apple M4 Pro with default thread settings. Treat small differences between models as noise, and don't read this as a ranking that holds for other data. The [Model Arena](feature-matrix.md) is how to compare models on your own.

## How to read the tables

Every model trains on 80% of the rows. **Quality is scored against the other 20%,** so copying the training data can't score well by itself.

| Row | What it is | What it tells you |
|---|---|---|
| Column floor | Each column drawn uniformly over its range or categories | What knowing nothing about shapes scores |
| Pair floor | Real columns shuffled independently | Shapes stay right and every link between columns is gone. A model must beat this on pair trends to have learned any links |
| Ceiling and copy control | The training rows themselves | How close real data gets to other real data, so no model should beat it by much. It's also what copying would score, so the privacy columns have to catch it |

The privacy columns:

- **Exact copies:** generated rows identical to a training row. Honest models should be near the rate at which unseen real rows match training rows by chance.
- **Closer to train:** the share of generated rows closer to a training row than to an unseen one, corrected for training rows left out of the comparison. About 50% is expected, and 100% means every row was memorized. The estimate moves by several points between runs, so the risk rating is judged on a lower bound.
- **Risk:** the Privacy Audit's rating. It's an empirical check on one dataset, not a privacy guarantee.

## Results

### UCI Adult, a real census extract

26049 training rows, 6512 held back, 15 columns, 300 epochs for neural models. Quality is scored against the held-back rows.

| | Quality | Column shapes | Pair trends | Validity | Exact copies | Closer to train | Risk | Time |
|---|---|---|---|---|---|---|---|---|
| Column floor: uniform | 44.6% | 47.0% | 42.3% | 100.0% | 0.0% | 46.3% | Low | - |
| Pair floor: shuffled columns | 87.7% | 99.0% | 76.5% | 100.0% | 0.0% | 50.6% | Low | - |
| Ceiling and copy control: the training rows | 98.4% | 99.0% | 97.8% | 100.0% | 100.0% | 98.6% | High | - |
| Gaussian copula | 90.7% | 94.9% | 86.6% | 100.0% | 0.0% | 47.4% | Low | 0s |
| TVAE | 88.7% | 89.0% | 88.3% | 100.0% | 0.0% | 55.2% | Low | 62s |
| CTGAN | 92.6% | 91.5% | 93.7% | 100.0% | 0.0% | 54.0% | Low | 274s |
| CopulaGAN | 95.7% | 97.2% | 94.2% | 100.0% | 0.0% | 53.2% | Low | 224s |

### Bike rentals, the built-in fictional sample

16000 training rows, 4000 held back, 10 columns, 300 epochs for neural models. Quality is scored against the held-back rows.

| | Quality | Column shapes | Pair trends | Validity | Exact copies | Closer to train | Risk | Time |
|---|---|---|---|---|---|---|---|---|
| Column floor: uniform | 54.9% | 71.8% | 37.9% | 98.0% | 0.0% | 57.7% | Low | - |
| Pair floor: shuffled columns | 83.1% | 99.0% | 67.2% | 100.0% | 0.0% | 53.7% | Low | - |
| Ceiling and copy control: the training rows | 99.1% | 99.0% | 99.1% | 100.0% | 100.0% | 96.4% | High | - |
| Gaussian copula | 96.3% | 96.2% | 96.5% | 100.0% | 0.0% | 50.6% | Low | 0s |
| TVAE | 91.7% | 92.1% | 91.2% | 100.0% | 0.0% | 57.0% | Low | 33s |
| CTGAN | 94.5% | 96.2% | 92.8% | 100.0% | 0.0% | 57.8% | Low | 84s |
| CopulaGAN | 93.4% | 91.9% | 95.0% | 100.0% | 0.0% | 47.0% | Low | 79s |

## What these show

- **Every model learned real structure.** On UCI Adult, all four beat the pair floor of 76.5% on pair trends by at least 10 points, and all four beat the column floor by more than 40.
- **The privacy check separates copying from modeling.** The copy control has the highest quality and is the only row rated High, at 96% to 99% closer to train. Models stay near 50%, with no exact copies.
- **The simplest model holds up.** The Gaussian copula trains in under a second. It's strongest of the four on the fictional sample, whose patterns suit it, and it's a sensible first try on any table.
- **Neural models earn their time on real data's links.** On UCI Adult, CTGAN and CopulaGAN reach pair trends of 94%, against the copula's 87%. They took about 4 minutes.
- **TVAE had the lowest overall quality on both datasets.** Its known limit with fine detail is in [decision D-039](clean-room/DECISIONS.md). It was also the fastest neural model.

## Training time at scale

Measured on the same machine with 100,000 synthetic rows and 20 columns, at 300 epochs:

| Model | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| TVAE | 4.9 minutes | 3.2 minutes | 3.8 minutes |
| CTGAN | 23 minutes | 12.3 minutes | 12.4 minutes |

Beyond about 4 threads, more threads don't help. Wider tables take longer, since a table's categories and modes set the network's width.

## Size, startup and memory

Measured on 10 November 2026 on the same machine, with release builds and all 32,561 rows of UCI Adult. These are wall-clock times for one run each, using the command line.

| What | Result |
|---|---|
| Desktop app | One 24.5 MB program, with nothing else to install |
| Command line | One 9.5 MB program |
| Command line startup | 3 ms, the median of 20 runs of `synthroute --help` |
| Gaussian copula: train | 0.14 s, peak memory 95 MB, including reading the CSV |
| Gaussian copula: generate 100,000 rows | 0.22 s, peak memory 207 MB, including writing the CSV |
| TVAE: train 10 epochs | 3.3 s, peak memory 191 MB |
| CTGAN: train 10 epochs | 12.4 s, peak memory 634 MB |

Neural models' memory doesn't grow with epochs, so these peaks hold for full-length training too. Full-length training times are in the tables above.

## Run it yourself

```
cargo run --release -p synthroute --example benchmark -- demo
cargo run --release -p synthroute --example benchmark -- data.csv [epochs]
```

Quality numbers repeat exactly on the same build and CPU. Times don't.

## The data

UCI Adult isn't stored in this repository. It's licensed CC BY 4.0: Becker, B. and Kohavi, R. (1996). Adult. UCI Machine Learning Repository. <https://doi.org/10.24432/C5XW20>. This run used the 32,561 rows of `adult.data`, with the documented column names added and `?` read as missing. Bike rentals is generated by this project, and describes no real people.
