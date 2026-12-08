<p align="center">
  <img src="brand/logo-mark.svg" width="112" alt="Behind Motion logo">
</p>

<h1 align="center">Behind Motion</h1>

<p align="center"><b>See where things are going.</b><br>
Point it at a video, pick a person (or let it find everything that moves), and it draws where they are most likely to go next, with the other possibilities and how sure it is.</p>

<p align="center">
  <a href="https://github.com/ECU-ONLY-ONE/behind-motion/actions/workflows/ci.yml"><img src="https://github.com/ECU-ONLY-ONE/behind-motion/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-007AFF?logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/OpenCV-contrib-5856D6?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Flask-web%20app-1D1D1F?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/GPU-not%20needed-34C759" alt="No GPU needed">
  <img src="https://img.shields.io/badge/ETH%2FUCY%20ADE-0.525%20m-30B0C7" alt="ETH/UCY ADE 0.525 m">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6E6E73" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/demo.gif" width="640" alt="Behind Motion predicting the paths of people walking across a courtyard">
</p>

---

## Why we built this

Most trajectory predictors you read about are big neural networks. They need training data, a GPU and a camera that never moves, and they usually give you one line with no idea how much to trust it.

We wanted something you can run on a normal laptop, on a video from your phone, that is honest about what it doesn't know. Behind Motion needs no training at all. It looks at how an object moved in the last second or two, tries a few simple explanations of that motion, checks which explanation would have predicted the recent past best, and uses that to forecast the future.

This is a prototype we built for our Report Writing course (Option B, original paper). The full paper is in [`docs/paper/paper.pdf`](docs/paper/paper.pdf).

## What it does

| Feature | What you see |
|---|---|
| **Intent Fan** | Four possible futures: *straight*, *turning*, *slowing* and *following the crowd*, each with a probability. |
| **Confidence Cone** | A shaded region around the prediction that widens with time and with doubt. |
| **Motion Memory** | The app learns where things usually go in this particular scene, while it watches, and uses that as a fourth guess. |
| **Steady Frame** | Cancels camera panning and shake, so a moving phone doesn't fool the predictor. |
| **Truth Check** | Every prediction is graded one second later. You see the hit rate live, per object and for the whole scene. |
| **Occlusion Coasting** | When two people cross and the tracker gets confused, the object keeps moving along its predicted path until it can be found again. |
| **Future Ghost** | A dashed box showing where the object will be at the look-ahead time. |
| **Plain words** | "Turning left", "Slowing down", "Standing still", "Hidden, estimating". |

<p align="center">
  <img src="docs/screenshots/interface-light.png" width="49%" alt="Light mode">
  <img src="docs/screenshots/interface-dark.png" width="49%" alt="Dark mode">
</p>

## Quick start

You need Python 3.9 or newer. That's it.

```bash
git clone https://github.com/ECU-ONLY-ONE/behind-motion.git
cd behind-motion
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Your browser opens at `http://127.0.0.1:5000`. Then:

1. Click **Try the sample** (a real video of people walking), or **Choose a video** to use your own.
2. Pick **All moving objects**, or **Objects I select** and drag a box around anyone you want to follow. You can add several boxes, on any frame.
3. Press **Analyze**, then play the video. Click any object to open its inspector.
4. Move the **Look ahead** slider, switch layers on and off, and **Export video** when you like what you see.

Space plays and pauses, the arrow keys step frame by frame (Shift for 10 frames).

### No browser? Use the command line

```bash
# every moving object
python -m behindmotion.cli data/samples/vtest.avi --out result.mp4

# one object, given as x,y,width,height on the first frame
python -m behindmotion.cli my_walk.mp4 --select 410,180,60,140 --horizon 2 --out walk.mp4 --json walk.json
```

## How it works

<p align="center"><img src="docs/paper/figures/fig_architecture.png" width="900" alt="Pipeline"></p>

1. **Frames** are read with OpenCV and scaled to at most 960 px wide.
2. **Steady Frame** finds background corners, follows them with Lucas-Kanade optical flow and fits a camera transform with RANSAC. Every stored position is moved into the current frame.
3. **Tracking.** In automatic mode, MOG2 background subtraction finds moving blobs and links them frame to frame. In select mode, each of your boxes is followed by the CSRT tracker, guarded by Occlusion Coasting.
4. **Prediction.** For each object we fit its recent velocity, turn rate and speed change, then roll out four futures in closed form. To weigh them, we hide the last 0.8 and 1.2 seconds, predict them from the older history, and score each model by its miss. A softmax over the misses gives the probabilities, the weighted mix gives the main path, and the spread plus the miss rate give the cone.
5. **Truth Check** compares each prediction with what really happened a second later.

Everything the interface draws comes from one JSON record per frame, so changing the look-ahead or the layers is instant.

## Results

All numbers come from the scripts in [`evaluation/`](evaluation) and ran on a 2-core CPU without a GPU.

**ETH/UCY benchmark** (34,161 test windows, observe 3.2 s, predict 4.8 s, one prediction per window, errors in metres):

| Method | ETH | HOTEL | UNIV | ZARA1 | ZARA2 | Average ADE / FDE |
|---|---|---|---|---|---|---|
| Constant velocity | 1.075 | 0.319 | 0.524 | 0.427 | 0.324 | 0.534 / 1.15 |
| **Behind Motion** | **0.980** | **0.298** | 0.534 | 0.473 | 0.339 | **0.525 / 1.13** |

Being honest: that's a small win overall, and constant velocity is still better on the ZARA scenes, where people stop and start in groups. Constant velocity is famously hard to beat without training ([Schöller et al., 2020](https://doi.org/10.1109/LRA.2020.2969925)). What we gain is the cone, which holds 62-66% of true positions at every horizon, the probabilities, and speed: 0.66 ms per prediction.

**Real video** (OpenCV pedestrian sequence, 33 people, 2,989 checks): 26.1 px average miss one second ahead, against 33.7 px for constant velocity.

**Moving camera** (same video with a simulated pan and shake): without Steady Frame the 1 s miss is 45.1 px; with it, 24.3 px, the same as a fixed camera.

Reproduce everything:

```bash
pip install -r requirements-dev.txt
python evaluation/eval_ethucy.py      # benchmark tables (about 1 minute)
python evaluation/eval_video.py       # real and moving-camera video tests
python evaluation/make_figures.py     # the charts used in the paper
pytest -q tests
```

## Project layout

```
behind-motion/
├── behindmotion/          the engine
│   ├── predictor.py       hypotheses, self back-test, fusion, cone, Motion Memory
│   ├── tracking.py        auto tracker, CSRT + Occlusion Coasting, Steady Frame
│   ├── pipeline.py        video -> per-frame predictions + Truth Check
│   ├── render.py          overlays for export and figures
│   ├── server.py          Flask API for the web app
│   └── cli.py             command-line tool
├── web/                   the interface (plain HTML, CSS, JS, no frameworks)
├── evaluation/            benchmark scripts, results and figure generator
├── data/                  sample video and ETH/UCY files (see data/README.md)
├── docs/
│   ├── paper/             IEEE paper (LaTeX source + PDF + figures)
│   ├── slides/            presentation (HTML + PDF)
│   └── screenshots/
├── brand/                 logo files, brand board and guide
├── tests/                 unit tests
└── run.py                 start the app
```

## Known limitations

- It doesn't model people avoiding each other, so dense crowds are harder.
- Automatic mode needs a mostly still camera. With a handheld video, use **Objects I select**.
- In a thick crowd the tracker can still swap two people. Coasting helps, but it doesn't make this impossible.
- Predictions are in pixels, so perspective makes far-away objects look slower.

Ideas for fixing these are in section VI of the paper. Pull requests are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).

## The team

**ECU ONLY ONE**

| Name | ID | Role |
|---|---|---|
| Dawood | 692500787 | Team leader |
| Aya Hany | 692501235 | Co-leader |
| Abdelrahman Mahmoud Abdelmoneim | 692500819 | Member |
| Yousef Mohamed | 692501301 | Member |
| Nourhan Maher Mohamed | 692501178 | Member |
| Shahd Tamer Maher | 692501247 | Member |

## Credits

- Pedestrian video: OpenCV sample data (`vtest.avi`).
- ETH dataset: Pellegrini et al., ICCV 2009. UCY dataset: Lerner et al., Computer Graphics Forum 2007.
- Built on [OpenCV](https://opencv.org), [NumPy](https://numpy.org) and [Flask](https://flask.palletsprojects.com).

## License

MIT. See [LICENSE](LICENSE). The datasets in `data/` belong to their original authors.
