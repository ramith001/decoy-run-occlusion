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
| 6 | `python metrica_exp.py` | Replication on Metrica data with real broadcast camera footprints |
| 7 | `python visibility.py` | Back-line camera visibility, A-League against top European leagues |
| 8 | `python figures.py` | Figures 1 and 2 in `figures/` |

`results/decoy_runs.csv` lists the 161 decoy runs found on the full data, with match, runner, defender, frames, deviation, threshold, share of frames on camera and hole value.

## Files

- `load.py` reads the SkillCorner tracking and phase files
- `detect.py` finds runs and classifies decoy runs
- `value.py` builds the counterfactual defender and values the created space with pitch control
- `sens.py` hides the engaged defender and repeats detection and valuation
- `robust.py` runs the robustness checks reported in the paper
- `metrica.py` reads the Metrica sample games and builds possession and organised phases from the events
- `metrica_exp.py` runs detection on Metrica data and hides players using SkillCorner camera footprints
- `visibility.py` compares how often the defending back line is on camera across the two SkillCorner releases
- `figures.py` draws the paper's figures

## Credit

Tracking data by [SkillCorner](https://skillcorner.com). Decoy run framework by Esposito, Cascioli and Angonese (2026), Hudl StatsBomb Performance Insights Research Competition.
