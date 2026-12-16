# VoiceMood: speech emotion recognition

Gajaguduru Mabu Basha (A00101238), Deep Learning Applications, University of Roehampton.

A fine-tuned Wav2Vec 2.0 model that guesses whether a short recording sounds neutral, happy, sad or angry, evaluated on actors it never heard, with a Flask app that takes a live microphone recording and runs on CPU through ONNX Runtime.

[![Open the live app](https://img.shields.io/badge/Open_the_live_app-ff5d6c?style=for-the-badge)](https://shiny-fortnight-4q79wx6pg59q27pwx-5000.app.github.dev)

The app runs in a GitHub Codespace, which goes to sleep when idle. If the button does not load, start the Codespace again or run the app locally (below).

## Milestones

| Milestone | Deliverable |
|---|---|
| 1. Proposal | [Presentation](report/Milestone1_Presentation_MabuBasha.pptx) |
| 2. Experiments | [Submitted Colab notebook](https://colab.research.google.com/drive/1dffD1lTXU8E-zKQSxT9NnML57V5vU_34) and the [extended notebook with baseline, test metrics and export](https://colab.research.google.com/drive/1ByEppO2vMqwaUacxTW6bVPYaW_JoocDZ) |
| 3. Application | This app and the [Milestone 3 report](report/Milestone3_Report_MabuBasha.pdf) |
| 4. Final report | [IEEE report](report/Milestone4_Report_MabuBasha.pdf) and [video and live demo script](report/VIDEO_SCRIPT.md) |

## Results

Test speakers were not used for training or model selection, seed 42.

| Model (same 112 RAVDESS test clips, actors 1, 9, 17, 19) | Accuracy | Macro F1 |
|---|---|---|
| Logistic regression on MFCC statistics | 0.500 | 0.432 |
| 2D CNN on MFCC (Milestone 2) | 0.554 | 0.477 |
| Wav2Vec 2.0, 6 layers, fine-tuned on RAVDESS + CREMA-D (served by the app) | **0.804** | **0.802** |

On all 652 test clips (14 speakers, RAVDESS + CREMA-D) the served model reaches 0.779 accuracy and 0.778 macro F1.

## Run it

Python 3.10 or newer. No GPU, no notebook and no internet connection are needed after installation.

```bash
git clone https://github.com/BashaGajaguduru/voicemood.git
cd voicemood
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                      # open http://localhost:5000
```

On macOS port 5000 may be taken by AirPlay. Use `PORT=5050 python app.py` instead. Run the tests with `python -m pytest -q`.

## Samples

- `artifacts/samples/`: eight clips from the test actors (selectable in the app) and four validation clips used by the parity test.
- `tests/unseen/`: three clips from outside the dataset, see [SOURCES.md](tests/unseen/SOURCES.md).

## Layout

| Path | Contents |
|---|---|
| `app.py` | Flask routes and input validation |
| `predictor.py` | Audio preprocessing and ONNX inference |
| `artifacts/` | Exported classifier, config, parity reference, sample clips |
| `templates/`, `static/` | Web interface |
| `tests/` | Parity, sample, unseen-input and invalid-input tests |
| `report/` | Presentation, reports, figures, video script |

## Data and credits

- Speech clips: RAVDESS, Livingstone and Russo (2018), https://zenodo.org/records/1188976, CC BY-NC-SA 4.0. Only the few clips the app and tests need are included, unmodified, for non-commercial coursework use.
- Additional training data: CREMA-D, Cao et al. (2014), Open Database License. Not redistributed here.
- Smooth scrolling: [Lenis](https://github.com/darkroomengineering/lenis) (MIT). Display font: Bricolage Grotesque (SIL OFL).

> Using the zip from Drive? The model file is not inside it (too large). Download `VoiceMood_classifier.onnx` from the same Drive folder and save it as `artifacts/classifier.onnx`, or clone this repository instead.
