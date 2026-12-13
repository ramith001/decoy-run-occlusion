# Decoy run detection under off-camera extrapolation

Code for the paper "Hidden by the Camera: Off-Camera Extrapolation and Decoy Run Detection in Broadcast Tracking Data".

It reimplements the decoy run framework of Esposito, Cascioli and Angonese (2026) on open broadcast tracking data, then tests how detection and valuation change when the engaged defender is hidden and his path is extrapolated.

## Data

The study uses the [SkillCorner Open Data](https://github.com/SkillCorner/opendata): 20 matches of the 2024/25 A-League at 10 Hz, with a flag for every player position saying whether it was seen on camera or extrapolated. The tracking files are stored with Git LFS, so install it before cloning:

```
git lfs install
git clone https://github.com/SkillCorner/opendata.git
```

By default the code looks for the matches in `opendata/data/matches`. To use another location, set `SKILLCORNER_MATCHES` to that folder.

The replication on fully tracked data uses the [Metrica Sports sample data](https://github.com/metrica-sports/sample-data):

```
git clone https://github.com/metrica-sports/sample-data.git
```

The code looks for it in `sample-data/data`, or in the folder set by `METRICA_DATA`.

The World Cup replication uses PFF FC's open [2022 World Cup dataset](https://www.blog.fc.pff.com/blog/enhanced-2022-world-cup-dataset). Download the `Tracking Data`, `Metadata` and `Rosters` folders into `pff-data/tracking`, `pff-data/metadata` and `pff-data/rosters` (or set `PFF_DATA`).

The Bundesliga replication uses the open DFL data from Bassek et al. (2025), available on [Hugging Face](https://huggingface.co/datasets/pysport/idsse-data). Download the XML files into `idsse-data/` (or set `IDSSE_DATA`).

The coverage comparison and the expected threat grid use [Hudl StatsBomb Open Data](https://github.com/statsbomb/open-data). Only the 281 matches listed in `statsbomb_selection.json` are needed; clone with a sparse checkout into `statsbomb-open-data/`.

The visibility comparison uses SkillCorner's first open release (9 European matches from 2019/20), which is still in the history of their repository. Extract it into `sc2020/` with:

```
cd opendata
mkdir -p ../sc2020
for m in $(git show 1ed50b7:data/matches.json | python -c "import json,sys;print(' '.join(str(x['id']) for x in json.load(sys.stdin)))"); do
  git show 1ed50b7:data/matches/$m/structured_data.json > ../sc2020/${m}_structured.json
  git show 1ed50b7:data/matches/$m/match_data.json > ../sc2020/${m}_match.json
done
```

## Setup

```
pip install -r requirements.txt
```

## Running

Run the scripts in this order from the repository folder:

| Step | Script | Output |
| --- | --- | --- |
| 1 | `python load.py` | Parses all matches into `cache/` |
| 2 | `python detect.py` | Runs, engagement, thresholds and decoy runs (`pairs.pkl`) |
| 3 | `python value.py` | Counterfactual validation and hole values (`pairs_valued.pkl`) |
| 4 | `python sens.py` | Occlusion experiment, line drift model (`sens.pkl`) |
| 5 | `python robust.py` | Constant velocity model, bootstrap intervals and visibility comparison |
| 6 | `python optical_exp.py metrica` and `python optical_exp.py bundesliga` | Replication on fully tracked data with broadcast camera footprints matched to the play (add `random` for unmatched footprints) |
| 6b | `python pff.py` then `python broadcast_exp.py pff` | Full replication on the 2022 World Cup |
| 6c | `python strat.py pff` | World Cup decoy rates by visibility within distance-to-ball bands |
| 6d | `python learned.py` then `python learned_test.py` | Learned extrapolation model, trained and tested on separate matches |
| 6e | `python xt.py`, then rerun steps 3 to 5 with `THREAT=xt` | Expected threat grid and the threat model check |
| 6f | `python sb360.py` | Defender camera coverage across StatsBomb 360 competitions and both tracking datasets |
| 6g | `python sensitivity.py` | Detection and occlusion results under different thresholds |
| 6h | `python reactive.py` | Reactive back-line model: training, validation and line-wide counterfactual |
| 6i | `python clips.py` | Blinded clips of flagged and unflagged runs for manual labelling |
| 7 | `python visibility.py` | Back-line camera visibility, A-League against top European leagues |
| 8 | `python figures.py` | Figures 1 and 2 in `figures/` |

`results/decoy_runs.csv` lists the 161 decoy runs found on the full data, with match, runner, defender, frames, deviation, threshold, share of frames on camera and hole value.

## Revised detector

Set `DETECT_V2=1` before running the scripts to use the revised detector from Section 5.14 of the paper. It drops runs where the ball leaves the pitch and treats a run as received if the runner comes within 1.5 m of the ball up to 3 s after it ends.

## Files

- `load.py` reads the SkillCorner tracking and phase files
- `detect.py` finds runs and classifies decoy runs
- `value.py` builds the counterfactual defender and values the created space with pitch control
- `sens.py` hides the engaged defender and repeats detection and valuation
- `robust.py` runs the robustness checks reported in the paper
- `metrica.py` reads the Metrica sample games and builds possession and organised phases from the events
- `bundesliga.py` reads the DFL open data and builds possession and organised phases
- `pff.py` reads the PFF World Cup tracking, rosters and metadata, with visibility flags
- `optical_exp.py` runs detection on fully tracked data and hides players using SkillCorner camera footprints
- `broadcast_exp.py` runs detection, the occlusion experiment, visibility rates and back-line coverage on a broadcast dataset
- `visibility.py` compares how often the defending back line is on camera across the two SkillCorner releases
- `strat.py` compares decoy rates by visibility within distance-to-ball bands
- `learned.py` trains the learned extrapolation model; `learned_test.py` compares it with the two rules on held-out matches
- `xt.py` builds the expected threat grid; set `THREAT=xt` to value holes with it
- `sb360.py` measures how many defending players are on camera in the final third
- `sensitivity.py` reruns detection and the occlusion test with each threshold varied
- `reactive.py` trains a shared model of the back line, rolls all four defenders forward, and values holes with a line-wide counterfactual
- `clips.py` exports blinded clips for checking detected runs by eye
- `figures.py` draws the paper's figures

## Credit

Tracking data by [SkillCorner](https://skillcorner.com). Decoy run framework by Esposito, Cascioli and Angonese (2026), Hudl StatsBomb Performance Insights Research Competition.
