# Evaluating segmentation

See [video segmentation](video.md) for the camera and embedding comparison and [the coffee pod pilot](object.md) for tracking an object alongside a gripper. The [cross-scene transport set](transport.md) adds 56 clips with paired targets and a blinded review workflow. The [camera and timing study](transport_followup.md) compares tracking rules with three small temporal models on DROID and ALOHA. The [occlusion study](transport_decisions.md) tests decisions before track loss, frame rates and sensor checks on 34 additional episodes.

We measure three different things. A **cut** splits the episode. A **typed event** records a sustained change with direction and, for grippers, a particular arm. A **review cursor** chooses where to open the video. None of these establishes grasp success or skill completion.

The [protocol](protocol.md) and [first video estimates](visual.json) were recorded before scoring. The [cursor experiment](followup.md) used [ten additional clips](followup.json). These are internal development studies. One AI reviewer estimated landmarks from paired 5 Hz camera sheets without sensor traces or prediction overlays. No human consensus labels are available.

## Local CPU results

F1 at ±250 ms uses one-to-one matches. The event baseline uses adjacent positions and a 0.10 speed threshold. The candidate uses an approximately 200 ms centered difference and 0.06. Both require 100 ms persistence and use a 200 ms minimum segment length. The default Forge command uses L2 PELT.

| Target | Sample | Event baseline | Candidate | Paired 95% interval for change |
|---|---|---:|---:|---:|
| Synthetic cuts | 60 test seeds × 3 rates × 7 conditions | 0.752 | 0.884 | +0.120 to +0.145 |
| DROID motion starts and pauses | 10 clips, 53 estimates | 0.488 | 0.438 | −0.141 to +0.048 |
| Cabinet jaw events by arm and direction | 10 clips, 94 estimates | 0.811 | 0.811 | Identical jaw detector |

The candidate reduced false cuts on 180 noisy stationary controls from 479 to 2. Its advantage did not carry over consistently to DROID. The ordering there reverses at ±500 ms. Keep the window opt-in. Confirm timing and units on your own robot before filtering any data.

On the paired 252-trial synthetic subset, L2 PELT scored 0.285, RBF PELT 0.000 and the candidate 0.873. RBF proposed 134 cuts, all outside ±250 ms. Position distributions can change mid-reach while our targets favor endpoints. The event method had a 24-setting development search and PELT used fixed BIC settings. These scores apply to this target and these settings.

A follow-up on Cabinet 030–039 compared display times for the same 106 events. Moving the cursor 160 ms later matched 81 of 108 video estimates within 100 ms, up from 34 at the threshold crossing. The ranking of cursor rules changed under simulated label jitter. Avoid a global time correction. Measurements on 353 complete episodes across six snapshots describe runtime and cut density only.

## Reproduce without downloads

From an editable checkout with the dependencies installed, the following uses generated inputs only. Install with `python -m pip install -e '.[dev,segment,lerobot,video]' pillow` if needed. Use a fresh output directory. Each command replaces its named outputs.

```bash
R=.cache/segmentation-run
mkdir -p "$R"
python -m bench.segmentation.tune > "$R/dev.json"
python -m bench.segmentation.baselines "$R/native.jsonl"
python -m bench.segmentation.evaluate "$R" --stage synthetic
python -m bench.segmentation.profile "$R/timing.jsonl"
```

The winning development configuration is fixed in `recorded.CANDIDATE`. Test IDs 100–159 are disjoint from development IDs 0–19. The first 12 test seeds have native PELT comparisons at all rates. Inspect `synthetic.json` for scores and `test.jsonl` for predictions, analytic targets and confirmation delays. The random control samples distinct nominal interior frames with the candidate's cut count, without enforcing spacing. The timing probe uses three warm trajectories and three repetitions per rate, excluding I/O and imports.

## Reproduce the recording study

Use the six full local LeRobot v3 snapshots pinned by revision in [recorded.py](recorded.py). These commands read from the Hugging Face cache without fetching data. Supply `--hub /path/to/hub` to the recording, alignment and cursor commands for a different cache. The recording pass checks episode order, frame indices, timestamps and the names of both ALOHA gripper columns. Only the alignment and camera-sheet steps require video.

```bash
python -m bench.segmentation.recorded "$R/observed.jsonl"
python -m bench.segmentation.recorded "$R/census.jsonl" --census
python -m bench.segmentation.alignment "$R/alignment.jsonl"
python -m bench.segmentation.cursor "$R/cursor.json"
python -m bench.segmentation.evaluate "$R" --stage aggregate
python -m bench.segmentation.diagnostics "$R"
```

For a fresh visual review, run these before inspecting predictions. Set `CABINET` and `DROID` to the corresponding snapshot directories.

```bash
python -m bench.segmentation.video aloha_mobile_cabinet "$CABINET" "$R/sheets"
python -m bench.segmentation.video droid_100 "$DROID" "$R/sheets"
python -m bench.segmentation.video aloha_mobile_cabinet "$CABINET" "$R/sheets" --followup
```

The last two analysis commands can run on saved measurements alone. They write `summary.json` and `diagnostics.json`. Aggregation records the current Python environment, so keep the original summary when rescoring elsewhere. Reported measurements used an Apple M5 Pro, Python 3.12.13, NumPy 2.2.6, SciPy 1.17.1, ruptures 1.1.10, PyArrow 23.0.1 and PyAV 15.1.0.

## Reading the scores

- We maximize ordered matches within a tolerance, then minimize total absolute timing error. Counts are pooled before F1. A timing error uses matched events only. Precision, recall or F1 with a zero denominator is undefined.
- We resample entire seeds or episodes in 2,000 paired draws. These intervals omit systematic reviewer error. The jitter analysis perturbs all estimates independently by up to 100 ms in 1,000 draws.
- After preliminary scoring we allowed 1 microsecond of numerical slack for inclusive tolerance endpoints on float32 timestamps. With 1 nanosecond of slack, the strict follow-up score for +160 ms was 0.654 instead of 0.757. The clip sampling interval is 200 ms. Avoid frame-level claims.
- Video scoring uses the half-open interval `[0.4, duration − 0.4)` in seconds. The follow-up fixes eligibility at the original crossing. Both arms can have events at the same time. Untyped cut scoring collapses duplicate times and ignores direction and arm.
- Keep raw measurements and media local. Run `python -m pytest --no-cov -q tests/test_segment.py tests/test_segment_benchmark.py` to check detector and scorer invariants.
