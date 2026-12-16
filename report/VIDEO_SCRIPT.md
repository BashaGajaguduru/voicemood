# Video and live demonstration script (about 11 minutes)

Use it for the recorded video and for speaking live in class. Say it in your own words.

## Before a live demo
1. Start the app 5 minutes early (the Codespace link, or `python app.py` locally) and open it in Chrome.
2. Record one test sentence and allow the microphone when Chrome asks.
3. Sit in a quiet place. If the microphone or wifi fails, use the sample clips.

## 0:00 Introduction (1 min)
"I am Mabu Basha, A00101238. My project is VoiceMood. 'I am fine' can sound happy, sad or angry. I wanted to know how much of that a small neural network can hear, on speakers it has never heard before."

## 1:00 Data and split (1.5 min)
Show the notebook, section 15.
- Two datasets: RAVDESS and CREMA-D. Four emotions, about 5,600 clips, 115 actors.
- Split by speaker: the 14 test speakers were never heard in training. Explain why.

## 2:30 Model (2 min)
- Wav2Vec 2.0, a model that already learned what speech sounds like. I kept its first six layers and fine-tuned them for the four emotions.
- Silence is trimmed and volume is normalised first.
- Exported to ONNX and compressed to 79 MB so it runs on a laptop CPU.

## 4:30 Results (2 min)
Show the confusion matrix.
- 78% accuracy, macro F1 0.78 on 652 clips from unseen speakers. Chance is about 25%.
- On the same four RAVDESS test actors: logistic regression 50%, my first CNN 55%, this model 80%.
- Angry is best. The main mistake is sad heard as neutral, because both are low energy.

## 6:30 Live demo (3 min)
1. Show the home page, scroll to Live demo.
2. Click an "Acted angry" clip, play it, read the prediction and the four scores.
3. Click an "Acted sad" clip and do the same.
4. Press **Record** and say in an annoyed voice: "Stop doing that right now, I have told you twice."
5. Press **Record** and say slowly and quietly: "I do not know what I am going to do now."
6. Whatever it answers, read the scores honestly. If it is wrong, say: "This is my voice and my microphone, which it has never heard. The model was trained on actors in a studio."
7. Upload a `.txt` file to show invalid input is handled.

## 9:30 A failure, explained (1 min)
"My first model, a CNN on MFCCs, got 55% and failed live: it had partly learned volume instead of emotion. I moved to Wav2Vec 2.0, added a second dataset and normalised the volume. Now whispering or speaking loudly into the mic does not change the answer by itself."

## 10:30 Conclusion (30 s)
"It works on speakers it has never heard and runs live, but it is trained on actors, so I would not use it for real decisions about people. Next I would test it on natural conversation."

## Likely questions
- **Why Wav2Vec 2.0?** It is pretrained on a large amount of speech, so it needs much less labelled emotion data and handles new voices better than MFCC features.
- **Why only six layers?** Smaller and faster, and it fits on GitHub and runs on a CPU.
- **Why split by actor?** Otherwise the model can recognise the person instead of the emotion.
- **Why macro F1?** The classes are not the same size; macro F1 counts each emotion equally.
- **Why ONNX?** The app then needs no PyTorch and runs fast on CPU.
