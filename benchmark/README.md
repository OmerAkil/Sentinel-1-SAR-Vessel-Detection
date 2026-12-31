# Evaluation protocol

Each unit is a scene observation. Several observations can refer to the same ship. The public split contains 150 scenes. The [scored list](scenes.csv) has 137 unique IDs. [Exclusions](excluded.csv) account for the other 13. Four scenes shared acquisition groups with the training or validation split, five lacked the required historical source and four had incomplete historical radar coverage at detector sites. The score is conditional on the 137 successful scenes.

## Matching

The evaluator works in fractional row and column coordinates on the 10 m grid. For each scene and stage, it first pairs as many reports as possible with reference marks at distances strictly below 200 m. Among solutions with the same pair count, it minimizes total distance. It sets aside reports paired to LOW marks in that assignment, removes all LOW marks, then repeats matching on the remaining reports and marks.

HIGH and MEDIUM vessel annotations contribute to the recall denominator. For precision, discard reports paired to LOW or unknown-class marks. Every remaining report counts once. Reports paired with explicit non-vessels and reports without a match count as benchmark false positives. A location match says nothing about the identity of the ship. This procedure scores vessel locations only and does not reproduce the full competition score.

## Reading the tables

- [scenes.csv](scenes.csv) contains the final counts by scene. The column `vessel` counts matched vessel marks. The column `reference_vessels` includes missed vessel marks. `reports` includes all outputs and `scored_reports` removes the excluded pairs.
- [stages.csv](stages.csv) contains pooled counts for each stage from the original lab evaluation. [summary.py](summary.py) checks that the final stage equals the sum of the scene counts. It recalculates scores from counts. Re-running all 137 spatial assignments would require all original inventories and annotations.
- [example.csv](example.csv) records the same quantities for the single demonstration scene. [check_example.py](check_example.py) can recompute all four assignments from the Adriatic GPU run and your local public.csv. The annotation file is excluded from this package.
- Recall is matches divided by reference vessels. Precision is matches divided by scored reports. F1 is twice the matches divided by the sum of the two denominators. Pool counts before division.

| Region | Scenes | Vessel matches | Reference vessels | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Adriatic | 40 | 6,464 | 8,422 | 76.75% | 16.23% |
| Gulf of Guinea | 33 | 4,331 | 4,937 | 87.73% | 16.44% |
| Iceland | 6 | 363 | 620 | 58.55% | 4.28% |
| North Sea and approaches | 58 | 8,221 | 10,440 | 78.75% | 12.12% |

The example is one of the 137 scenes. It matched 80 of 111 eligible annotations. Of its 1,591 reports, 48 were excluded for LOW matches, 35 matched explicit non-vessels and 1,428 were unmatched. Its 72.07% recall and 5.18% precision describe this scene alone.

## Reference run

This check is separate from inference and needs no labels. Run it after processing the original xView3 archive for 028df92a2e68b7bap. Use a shell in the repository root.

~~~bat
.venv\Scripts\python.exe -I benchmark\verify_reference.py runs\adriatic
~~~

The verifier checks six output files against the run's own hashes. It then compares 18 fields to [control.json](control.json), including the source archive, grid eligibility, ordered candidate positions, detector ranks, classifier chips, votes above 0.5 and final decisions. A mismatch returns a nonzero status. The test allows differences in raw probabilities that leave the compared decisions unchanged.

Two Windows runs on a GeForce RTX 3060 reproduced the same reference output.

| Run | Setup | Scene processing | Fields matched |
|---|---|---:|---:|
| [Original GPU environment](reference_gpu.json) | Existing Python packages, checkpoint and map cache | 19 min 19 s | 18/18 |
| [Fresh installation](clean_install.json) | New Python environment, exported CircleNet weights and fresh downloads | 19 min 16 s | 18/18 |

The fresh installation took 11 min 20 s. The entire check took 30 min 56 s including setup, diagnostics and comparison. The program downloaded the classifiers, scene, maps and radar history. The CircleNet tensor file was already present and verified against the trained model. The published installer adds a download step for machines that lack that file. Scene processing and inference code are unchanged.

The example produced 4,645 proposals. Selection retained 1,882, classifier voting retained 1,841 and the final contrast check retained 1,591. This scene is already in the 137-scene evaluation and contributes no additional independent test data.

### Audit the metrics

With your own public.csv, the second command recomputes the matches for the reference scene. Keep the annotations outside this repository. The first command needs only the bundled aggregate and per-scene tables.

~~~bat
.venv\Scripts\python.exe -I benchmark\summary.py
.venv\Scripts\python.exe benchmark\check_example.py runs\adriatic D:\private\public.csv
~~~
