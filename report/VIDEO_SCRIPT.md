# Video and live demonstration script (about 11 minutes)

Use it for the recorded video and for speaking live in class. Say it in your own words.

## Before a live demo
1. Start the app 5 minutes early (the Codespace link, or `python app.py` locally) and open it in Chrome.
2. Record one test sentence and allow the microphone when Chrome asks.
3. Sit in a quiet place. If the microphone or wifi fails, use the sample clips.

## 0:00 Introduction (1 min)
"I am Mabu Basha, A00101238. My project is VoiceMood. 'I am fine' can sound happy, sad or angry. I wanted to know how much of that a small neural network can hear, on speakers it has never heard before."

## 1:00 Data and split (1.5 min)
Show the notebook, sections 2 and 4.
- RAVDESS, four emotions, 672 clips, 24 actors.
- Split by actor: 16 to train, 4 to validate, 4 to test. Explain why.

## 2:30 Model (2 min)
Show sections 5 and 7.
- Audio to 40 MFCCs, like a picture of the sound.
- Three convolution layers, about 286,000 parameters.
- Baseline: logistic regression on the same split.

## 4:30 Results (2 min)
Show the confusion matrix.
- CNN 55% accuracy, macro F1 0.48. Baseline 50% and 0.43. Chance is about 25 to 29%.
- Angry is best. Neutral is worst and is mostly called sad. Explain why.

## 6:30 Live demo (3 min)
1. Show the home page, scroll to Live demo.
2. Click an "Acted angry" clip, play it, read the prediction and the four scores.
3. Click an "Acted sad" clip and do the same.
4. Press **Record** and say in an annoyed voice: "Stop doing that right now, I have told you twice."
5. Press **Record** and say slowly and quietly: "I do not know what I am going to do now."
6. Whatever it answers, read the scores honestly. If it is wrong, say: "This is my voice and my microphone, which it has never heard. The model was trained on actors in a studio."
7. Upload a `.txt` file to show invalid input is handled.

## 9:30 A failure, explained (1 min)
"When I first deployed it, every normal recording came out Angry. The dataset is very quiet, so the model had learned that loud means angry. I fixed it by matching the volume of new audio to the training data. A better fix would be volume augmentation during training."

## 10:30 Conclusion (30 s)
"It is better than the baseline and works live, but it is not reliable enough for real decisions about people. Next I would try wav2vec 2.0 features and test on natural speech."

## Likely questions
- **Why MFCC and not wav2vec 2.0 as in your proposal?** It trains in minutes and runs on a laptop CPU in milliseconds. wav2vec 2.0 is the next step.
- **Why split by actor?** Otherwise the model can recognise the person instead of the emotion.
- **Why macro F1?** Neutral has half as many clips; macro F1 counts each emotion equally.
- **Why ONNX?** The app then needs no PyTorch and runs fast on CPU.
