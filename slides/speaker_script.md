# Team 12, HABS Neuro-AI Hackathon 2026: speaker script (v9)

Planned 9:50 of speech for a 10:00 slot. [click] marks a click that reveals the next element.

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

First step: what the body does. Finding one. On average, it answers in a fixed order. In the first second, slow waves rise in the brain. Between one and three seconds, the heart slows and breathing gets shallower. Sweat comes last, from four to ten seconds. [click] A control tells us what this means. People who stayed calm during the same clips showed the same alpha drop, but their heart and sweat showed no extra change. So the heart and the skin follow what people feel, not just what they see. Ashley.

## 7. The heart (Ashley, 35 s)

Finding two. The heart surprised us. Under stress, it brakes harder than in calm clips. Each beat comes about five milliseconds later, through the vagus nerve. [click] We checked twelve ECG measures, beat by beat, and nothing else moves. This fits an orienting reflex. The body freezes a little to pay attention. Sustained stress and acute pain usually speed the heart up.

## 8. Types of stress (Ashley, 35 s)

Second step: is there one stress, or several? Finding three. On average, emotions differ. Fear moves every sensor. Disgust slows the heart without sweat. Anger raises brain waves and sweat. Sadness barely moves anything. [click] But on a single clip, these differences vanish. When we map thousands of clips by their body response, the emotions do not form islands. They mix.

## 9. One signature (Ashley, 40 s)

Finding four. Each sensor alone cannot tell emotions apart. So we asked whether the links between organs can. We trained JEPA networks, which learn without labels to guess one organ's signal from the others. [click] In fear, and only in fear, the brain, the heart and breathing predict sweat better than in neutral clips. [click] And this holds on 62 people the networks never saw, in two different networks. Single clips are noisy, but fear leaves one pattern that replicates. Mathias will now show whether a model can read stress in a new person.

## 10. Which sensors (Mathias, 30 s)

Third step, the models. Until the test set, every score comes from cross-validation, with people and video themes held out together. Finding five: brain waves and sweat carry the signal. Nine sweat measurements score 0.56 alone, almost the 0.57 of all 284. [click] Remove the heart or breathing, and almost nothing changes.

## 11. Small beats big (Mathias, 35 s)

Finding six: smaller wins. On top, our EEG network, 2,913 parameters trained from scratch on the raw EEG. Below, REVE, a foundation model pretrained on 60,000 hours of EEG. We retrained 13 million of its parameters on our data. The tiny one scores higher, 0.57 against 0.55. [click] Our hypothesis is that with only 228 people to learn from, a big model memorizes the people and the clips instead of the stress. Frozen, REVE also scores 0.57, so the retraining is what hurts. [click] Which may imply that more people would help more than a bigger model.

## 12. Our network (Mathias, 45 s)

Finding seven: raw signals are enough. We built our own small network, CompactMMFBCSPNet, 24 thousand parameters, that reads all four signals at once, raw. A gate then weighs the sensors. [click] In training, we switch sensors off at random, so that it does not lean on just one. [click] With no hand-made measurements at all, it matches the 284 measurements we built by hand. [click] Our hypothesis is that ten seconds carry a weak, mostly linear signal, and hand-made measurements already capture it. Which may imply that the next gain comes from combining models that make different errors.

## 13. The final model (Mathias, 40 s)

Our final model is the 6-family stack. It averages 29 models: hand-built body and brain measurements, frozen foundation models like REVE, brain connectivity, and small networks on the raw signals. [click] All are trained on the development block, 228 people. [click] Each model's score is standardized, then the 29 scores are averaged with equal weights. No weight is learned. [click] We picked this rule among six by cross-validation, then froze it and tested it once.

## 14. The test set (Mathias, 25 s)

Here is our test set. HABS warned that a model can look good just by recognizing the video, so we hold out both people and video themes. The development block, 55 percent of the clips, is for training and every model choice. Then three test blocks: new people, our main test, new videos, and both new.

## 15. The result (Mathias, 40 s)

Here is the result. On the 78 new people of the test set, the 6-family stack reaches an AUC of 0.59, against 0.56 for the Ridge baseline. [click] 50 of these 78 people get a better score than with the Ridge baseline. [click] On new videos, 71 people, the stack reaches 0.67 against 0.63. On both new, only 30 people, there is no gain, 0.55 against 0.57. Ashley.

## 16. Signal to trend (Ashley, 25 s)

Finding eight. What does this mean for a monitor? One ten-second clip is still too noisy for an alarm. But combine ten clips, under two minutes, and even our Ridge baseline climbs from 0.57 to 0.68. [click] So a monitor should track a trend over a minute or two, not raise a ten-second alarm.

## 17. Next (Ashley, 35 s)

This brings us back to the patients who cannot speak. [click] In a young child, pain mixes the injury signal with fear and distress, and today's monitors cannot separate them. [click] In healthy adults, we now have a reference for distress without pain. The brain reacts first, the heart brakes, sweat comes last, and in fear, brain, heart and breathing move with sweat. [click] Next, with clinicians, we test whether this profile separates distress from painful procedures in children.

## 18. Thank you (Ashley, 25 s)

To sum up. Our result: 0.59, the AUC of our 6-family stack on new people. Plus five milliseconds: the heart brakes harder, and nothing else on the ECG moves. 2,913 parameters beat thirteen million. And two minutes to turn the signal into a trend. Ten seconds reveal a response, not yet an alarm. Our code and paper are public. Thank you.

## Backup slides for questions

- **Is the label really stress?**: The label captures self-reported unpleasant, activated moments. 89 percent name a negative emotion first. It measures brief threat appraisal rather than sustained clinical stress.
- **What does the model pick up?**: If asked whether we decode the person or the video: within the same clip, ranking viewers drops to 0.525, which suggests that part of what transfers is the shared response to the clip. The pre-clip score of 0.537 fits carryover between trials.
- **All model scores**: All scores are within-person ROC-AUC on 208 eligible development participants, out of 314 adults, with unseen people and unseen themes and a strict 10-second window.
- **ECG details**: Twelve beat-level ECG measures. Only the RR interval and heart rate change. The four QT measures follow heart rate and go back to about zero after correction.
- **Model size**: Score against trainable parameters. Our small networks reach 0.56 to 0.57. Frozen foundation models with large body encoders, and fine-tuned ones from 13 to 20 million parameters, score 0.52 to 0.555.
- **More complexity, lower score**: Every step toward more complexity lowers the score on new people and themes. Boosted trees are the only model that gains from the two seconds after the clip, which is why we cut at ten seconds.
- **Why averaging works**: The gain comes from averaging families that make different errors. Body and brain predictions correlate at r = 0.045 to 0.127. Leaving out the frozen foundation models or the body measurements lowers the score significantly.
- **JEPA details**: PhysioJEPA plus 0.046, interval 0.015 to 0.081. REVE multimodal JEPA plus 0.050, interval 0.012 to 0.090. The other emotions are near zero.
- **Inside our four-signal network**: CompactMMFBCSPNet, 24,083 parameters, trained from scratch on the strict -3 to 10 s window. With large body encoders (774k parameters) the multimodal model fell to 0.525.
- **What HABS can reuse**: Protocol, signals, recipe and the ECG polarity fix. Code, aggregates and paper are public; raw data stays with HABS.
- **Will it hold over time?**: Longitudinal: 169 people came back one week later. Personalization still lowered accuracy at 40 labeled trials. The brain-to-heart gain vanishes against a strong body model.
