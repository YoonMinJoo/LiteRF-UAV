# LiteRF-UAV

**Lightweight, centre-frequency-robust RF spectrogram representation for UAV identification, plus Drone Tracer for burst-level signal tracing.**

수집 조건(중심주파수)이 바뀌어도 다시 학습하지 않아도 되는 경량 RF 표현과 무인기 기종 식별 모델, 그리고 스펙트로그램에서 무인기 신호 버스트를 추적하는 Drone Tracer를 제공합니다.

> This work was supported by the 2026 High-Performance Computing Support Program (GPU) of the National IT Industry Promotion Agency (NIPA), Korea.
> 본 연구는 정보통신산업진흥원(NIPA) 2026년 고성능컴퓨팅 지원사업(GPU)의 지원을 받아 수행되었습니다.

---

## Why

RF-based UAV identifiers are usually trained on spectrograms captured with one fixed front-end setting (centre frequency, sample rate, FFT size). When that setting changes, the signal lands somewhere else in the image and the model has to be retrained on newly collected data. Raw RF data is also heavy: one 0.1 s capture at 20 MS/s (cf32) is about 16 MB.

In the dataset used here, each UAV model was recorded at a single centre frequency (2.430 / 2.450 / 2.475 GHz), so a classifier can partly rely on *where* a signal sits in the band rather than *what* it looks like. LiteRF-UAV targets both problems:

| Problem | Approach |
|---|---|
| Heavy inputs | 1200×1200 RGB spectrogram (~1.5 MB PNG) → 128×128 uint8 (16 KB), **~95× smaller** |
| Centre-frequency dependence | Random frequency-axis shift augmentation + global-average-pooled CNN |
| Receiver / background response | Optional per-frequency-row median normalisation |
| Interpretability | Drone Tracer: burst detection, time–frequency extent, hop sequence |

## Results

Dataset: 14 UAV models × 6 locations (3 indoor, 3 outdoor) × 5 flight states × 2 signal types. Trained on a stratified subset (53,760 train / 10,080 val), evaluated on the full test split (20,160). Task: UAV model identification (14 classes). Single NVIDIA H200; 15 epochs take about 6 minutes per model.

**Frequency shift** = circular shift of the frequency axis by the given fraction of the band, simulating a centre-frequency retune.

| Model | Params | Acc @ 0% | @ 5% | @ 10% | @ 25% | @ 50% | Latency (ms, bs=1) |
|---|---|---|---|---|---|---|---|
| Baseline (raw, no shift aug) | 296K | **97.8** | 89.1 | 91.5 | 95.6 | 95.7 | 0.67 |
| Raw + shift aug | 296K | 97.2 | **97.4** | **97.4** | **97.3** | **97.3** | 0.66 |
| LiteRF (row-norm + shift aug) | 296K | 96.9 | 97.0 | 96.9 | 97.0 | 96.8 | 0.63 |

![robustness](results/robustness.png)

Findings:
- The baseline loses up to **8.7 points** when the band is shifted by only 5%, which shows it relies on absolute frequency position.
- Shift augmentation keeps accuracy flat (within 0.2 points) across all shifts at a cost of 0.6 points on unshifted data.
- Row normalisation gave no extra benefit under this simulation. The simulation only moves the signal and does not change the receiver response, which is what row normalisation is designed to remove; testing it needs captures from a different receiver.

Accuracy by location (no shift), see [results/README.md](results/README.md).

### Drone Tracer

![tracer](docs/tracer_example.png)

Evaluated on 2,000 random test images against the bbox labels. Labels mix two granularities (single bursts for some models, whole hopping bands for others), so IoU is not meaningful; we report region agreement instead.

| Metric | Value |
|---|---|
| Labelled regions containing ≥1 traced burst | 73.5% |
| Traced bursts inside a labelled region | 31.1% |
| Traced bursts per image | 36.1 |
| Time per image (CPU, 1 core) | ~0.14 s |

The tracer is a v0.1 prototype: it finds bursts that are not inside any labelled region (some are visible unlabelled signals, some are noise), and has not been tuned per environment.

## Limitations

- The test split is a random split of the same sessions and locations as training, so the 97% figures are in-distribution. Leave-one-location-out evaluation is future work.
- The frequency shift is simulated by a circular shift of the spectrogram. Real retuning also changes filtering at the band edges.
- Only UAV model identification is evaluated. Flight-state classification and detection (bounding boxes) are not.
- Model weights and the dataset are not released.

## Usage

```bash
pip install -r requirements.txt

# 1) build compact caches (expects <root>/{1.Train,2.Validation,3.Test}/2.라벨링데이터/{spec,bbox}/...)
python -m litrf.preprocess --split-root $DATA/3.Test       --out cache/test
python -m litrf.preprocess --split-root $DATA/2.Validation --out cache/val   --per-group 12
python -m litrf.preprocess --split-root $DATA/1.Train      --out cache/train --per-group 64

# 2) train + evaluate (writes results/<name>/metrics.json)
python -m litrf.train --cache cache --out results/litrf --repr rownorm --shift-aug

# 3) summary table and plot
python -m litrf.report --results results

# Drone Tracer on one spectrogram (optionally with a trained checkpoint)
python -m litrf.tracer spec.png --model results/litrf/model.pt --out tracer_out
python -m litrf.eval_tracer --split-root $DATA/3.Test --n 2000
```

Or run everything: `DATA_ROOT=/path/to/data bash scripts/run_all.sh`

## Repository layout

```
litrf/
  preprocess.py   PNG + JSON -> compact uint8 cache
  transforms.py   row normalisation, frequency-shift simulation, augmentation
  model.py        LiteRFNet (~0.3M params)
  train.py        training + evaluation under frequency shifts
  report.py       results table and robustness plot
  tracer.py       Drone Tracer (burst tracing, hop sequence, visualisation)
  eval_tracer.py  tracer vs label evaluation
results/          metrics (JSON), summary, plots
docs/             figures
```

## License

Apache License 2.0. Copyright 2026 AMGINE Co., Ltd.
