# Team 12, HABS Neuro-AI Hackathon 2026: speaker script (v8)

Planned 9:15 of speech for a 10:00 slot. [click] marks a click that reveals the next element.

## 1. Title (Aurélien, 10 s)

Good afternoon. I am Aurélien, with Ashley and Mathias, Team 12. We asked what ten seconds of brain and body signals can tell us about acute stress.

## 2. The problem (Aurélien, 30 s)

Some patients cannot tell us how they feel. A newborn. A sedated patient in intensive care. At the kick-off, HABS named measuring what cannot be expressed as a major challenge in healthcare. These patients cannot speak, but their brain, heart, skin and breathing still respond. Can sensors read that response, fast and reliably enough to help clinicians?

## 3. Our question (Aurélien, 25 s)

We turned this into one question. Can ten seconds of signals detect acute stress in someone the model has never seen? We answer it in three steps. What does the body do in ten seconds? Is there one stress, or several? And can a model read it in a person it has never seen?

## 4. Data (Aurélien, 30 s)

To learn what these signals mean, we first need people who can tell us how they feel. HABS recorded 314 healthy adults watching ten-second videos, almost 23,000 clips in total. Four sensors: an EEG cap for the brain, ECG electrodes for the heart, a belt for breathing, and two electrodes on the fingers for sweat. [click] Each person watched dozens of clips, from 84 video themes, and rated how they felt after each one.

## 5. The task (Aurélien, 45 s)

It is a binary classification problem, one prediction per ten-second clip. The input X is what the four sensors record, from three seconds before the clip up to ten seconds, never after. The target y comes from the rating given after the clip. [click] A clip is stressful when valence is 4 or less and arousal 6 or more, which is 24 percent of clips. From X we compute 284 measurements, or our networks read the raw signals. [click] The metric is ROC-AUC, computed within each person and then averaged. It needs no threshold, it handles the imbalance, and it removes each person's own baseline.

## 6. The body responds in order (Aurélien, 40 s)

First step: what the body does. On average, it answers in a fixed order. In the first second, slow waves rise in the brain. Between one and three seconds, the heart slows and breathing gets shallower. Sweat comes last, from four to ten seconds. [click] A control tells us what this means. People who stayed calm during the same clips showed the same alpha drop, but no change in heart or sweat. So the heart and the skin follow what people feel, not just what they see. Ashley.

## 7. The heart (Ashley, 35 s)

The heart surprised us. Under stress, each beat comes about five milliseconds later. The heart brakes, through the vagus nerve. [click] We checked twelve ECG measures, beat by beat, and nothing else moves. This fits an orienting reflex. The body freezes a little to pay attention. Sustained stress and acute pain usually speed the heart up.

## 8. Types of stress (Ashley, 35 s)

Second step: is there one stress, or several? On average, emotions differ. Fear moves every sensor. Disgust slows the heart without sweat. Anger raises brain waves and sweat. Sadness barely moves anything. [click] But on a single clip, these differences vanish. When we map thousands of clips by their body response, the emotions do not form islands. They mix.

## 9. One signature (Ashley, 40 s)

Each sensor alone cannot tell emotions apart. So we asked whether the links between organs can. We trained JEPA networks, which learn without labels to guess one organ's signal from the others. [click] In fear, and only in fear, the brain, the heart and breathing predict sweat better than in neutral clips. [click] And this holds on 62 people the networks never saw, in two different networks. Single clips are noisy, but fear leaves one pattern that replicates. Mathias will now show whether a model can read stress in a new person.

## 10. Small beats big (Mathias, 35 s)

Third step, the models. Until the test set, every score comes from cross-validation, with people and video themes held out together. Learning one: smaller wins. On the left, our EEG network, MultiScaleEEGNet, 2,913 parameters trained from scratch on the raw EEG. On the right, REVE, a foundation model pretrained on 60,000 hours of EEG. We retrained its top four layers on our data, 13 million parameters. The tiny one scores higher, 0.57 against 0.55. [click] With only 228 people to learn from, a big model memorizes the people and the clips instead of the stress.

## 11. Our network (Mathias, 40 s)

Learning two: raw signals are enough. We built our own small network that reads all four signals at once, raw. Each signal gets a tiny branch. A gate then weighs the sensors. [click] In training, we switch sensors off at random, so that it does not lean on just one. [click] With no hand-made measurements at all, it matches the 284 measurements we built by hand.

## 12. The final model (Mathias, 40 s)

Our final model is the 6-family stack. It averages 29 models: hand-built body and brain measurements, frozen foundation models like REVE, brain connectivity, and small networks on the raw signals. [click] All are trained on the development block, 228 people. [click] Each model's score is standardized, then the 29 scores are averaged with equal weights. No weight is learned. [click] We picked this rule among six by cross-validation, then froze it and tested it once.

## 13. The test set (Mathias, 35 s)

Before the scores, the test set. HABS warned us that a model can look good just by recognizing the video. So we split both the people and the video themes. 228 people and 66 themes form the development set. [click] Every model choice is made there, by cross-validation. The test set has three parts: 86 new people on known themes, known people on 18 new themes, and a small corner where both are new. [click] Within-person AUC needs both classes in a person, so 78, 71 and 30 people are scored.

## 14. The result (Mathias, 30 s)

Here is the result. On the new people of the test set, the 6-family stack reaches an AUC of 0.59. Take a stressful clip and a calm clip from a new person. 59 times in 100, it scores the stressful one higher. [click] The Ridge baseline scores 0.56 on the same people, and 64 percent of people improve. The other two test blocks are in backup. Ashley.

## 15. Signal to trend (Ashley, 25 s)

Learning three. What does this mean for a monitor? One ten-second clip is still too noisy for an alarm. But combine ten clips, under two minutes, and even our Ridge baseline climbs from 0.57 to 0.68. [click] So a monitor should track a trend over a minute or two, not raise a ten-second alarm.

## 16. Next (Ashley, 35 s)

This brings us back to the patients who cannot speak. [click] In a young child, pain mixes the injury signal with fear and distress, and today's monitors cannot separate them. [click] In healthy adults, we now have a reference for distress without pain. The brain reacts first, the heart brakes, sweat comes last, and in fear, brain, heart and breathing move with sweat. [click] Next, with clinicians, we test whether this profile separates distress from painful procedures in children.

## 17. Thank you (Ashley, 25 s)

To sum up. Our result: 0.59, the AUC of our 6-family stack on new people. Plus five milliseconds: the heart brakes, and nothing else on the ECG moves. 2,913 parameters beat thirteen million. And two minutes to turn the signal into a trend. Ten seconds reveal a response, not yet an alarm. Our code and paper are public. Thank you.

## Backup slides for questions

- **Test set, all blocks**: Final model against the Ridge baseline on each test block. New people 0.587 vs 0.563, paired gain +0.025 [0.008, 0.041]. New videos 0.667 vs 0.632, gain +0.035 [0.006, 0.064]. Both new, 30 people, 0.554 vs 0.575, no gain.
- **Is the label really stress?**: The label captures self-reported unpleasant, activated moments. 89 percent name a negative emotion first. It measures brief threat appraisal rather than sustained clinical stress.
- **What does the model pick up?**: If asked whether we decode the person or the video: within the same clip, ranking viewers drops to 0.525, which suggests that part of what transfers is the shared response to the clip. The pre-clip score of 0.537 fits carryover between trials.
- **All model scores**: All scores are within-person ROC-AUC on 208 eligible development participants, out of 314 adults, with unseen people and unseen themes and a strict 10-second window.
- **ECG details**: Twelve beat-level ECG measures. Only the RR interval and heart rate change. The four QT measures follow heart rate and go back to about zero after correction.
- **Model size**: Score against trainable parameters. Our small networks reach 0.56 to 0.57. Frozen foundation models with large body encoders, and fine-tuned ones from 13 to 20 million parameters, score 0.52 to 0.555.
- **JEPA details**: PhysioJEPA plus 0.046, interval 0.015 to 0.081. REVE multimodal JEPA plus 0.050, interval 0.012 to 0.090. The other emotions are near zero.
- **Inside our four-signal network**: CompactMMFBCSPNet, 24,083 parameters, trained from scratch on the strict -3 to 10 s window. With large body encoders (774k parameters) the multimodal model fell to 0.525.
- **What HABS can reuse**: Protocol, signals, recipe and the ECG polarity fix. Code, aggregates and paper are public; raw data stays with HABS.
- **Will it hold over time?**: Longitudinal: 169 people came back one week later. Personalization still lowered accuracy at 40 labeled trials. The brain-to-heart gain vanishes against a strong body model.
