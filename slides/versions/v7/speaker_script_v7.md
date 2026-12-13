# Team 12, HABS Neuro-AI Hackathon 2026: speaker script

Planned 8:50 of speech for a 10:00 slot. [click] marks a click that reveals the next element.

## 1. Title (Aurélien, 10 s)

Good afternoon. I am Aurélien, with Ashley and Mathias, Team 12. Our question: what can ten seconds of brain and body signals tell us about acute stress?

## 2. The problem (Aurélien, 35 s)

Some patients cannot tell us how they feel. A newborn. A sedated patient in intensive care. At the kick-off, HABS described measuring what can't be expressed as a major challenge in healthcare. These patients cannot speak, but their brain, heart, skin and breathing still respond. So the question is whether sensors can read that response, fast and reliably enough to help clinicians.

## 3. Our question (Aurélien, 35 s)

We narrowed it to one question: can ten seconds of multimodal signals detect acute stress in someone the model has never seen? We split it into three: which organs respond and when, whether there are distinct types of stress, and how well a model can detect it. [click] Our short answer, up front: on average, the body responds clearly and in order. For one person and one clip, detection stays modest: 0.61 AUC, where 0.50 is chance.

## 4. Data (Aurélien, 35 s)

HABS gave us 314 healthy adults watching short videos: almost 23,000 ten-second trials, with EEG, ECG, skin conductance and breathing. After each clip, people rated how unpleasant and how activated they felt, and ranked the emotions they felt. We call a trial stressful when it is clearly unpleasant and clearly activating: about one trial in four. We checked that label: in 89 percent of these trials, people named a negative emotion first. We left eye tracking out, because it was misaligned with the videos.

## 5. The body responds in order (Aurélien, 45 s)

First finding: on average, the body responds in a consistent order. Within one second, slow delta waves rise in the brain. Between one and three seconds, the heart slows and breathing gets shallower. Sweat comes last, from four to ten seconds. [click] A control matters here. People who stayed calm during clips that distressed most viewers showed no clear change in heart or sweat, while their alpha waves dropped just as much. So alpha tracks attention, and the heart and skin follow what people report feeling.

## 6. The heart (Aurélien, 35 s)

The heart surprised us. We measured twelve cardiac markers, beat by beat. [click] Only one change stands out: the gap between two beats grows by about five milliseconds. That fits the vagus nerve braking the heart. [click] The PR segment, the QRS and short-term heart-rate variability stay flat, [click] and the QT changes disappear once we correct for heart rate. That fits a short clip: it triggers an orienting reflex, while sustained stress or pain usually speeds the heart up. Ashley will now show what happens across emotions.

## 7. Types of stress (Ashley, 50 s)

Second question: are there distinct types of stress? On average, yes. Fear moves every sensor. Disgust slows the heart without sweat. Anger raises early delta and late sweat. Sadness shows almost no response. [click] But averages hide the single trial. When we compare 4,900 single trials, the seven emotions overlap: around any trial, 15 percent of its nearest neighbors share its emotion, against 14.3 by chance. [click] We also trained multimodal JEPA models, which learn how each organ predicts the others. One effect holds on 62 new people: in fear, the brain, the heart and breathing predict sweat more strongly. Mathias will now show how well a model can detect stress.

## 8. How we tested (Mathias, 45 s)

To answer the third question honestly, we had to stop the model from cheating. The HABS briefing warned that high accuracy may only reflect recognizing the video. [click] So in development, every comparison holds out people and video themes together. [click] Model preprocessing is fitted inside the training folds. [click] We cut at ten seconds, before the rating screen can appear. [click] And the final test sets stayed locked until the very end. [click] Three controls that should know nothing, the trial order, shuffled labels and features from before the clip, all land at chance.

## 9. Models (Mathias, 35 s)

On our 284 hand-built features, every model beats chance and every model stays modest. The best one is also the simplest: a Ridge model reaches 0.57 AUC, where 0.5 is chance. [click] In all five model families we tested, more complexity lowered the score: a random forest drops from 0.56 to 0.53 when its trees grow without limit.

## 10. The stack (Mathias, 40 s)

Then we combined models. A stack here is simple: six model families each predict stress on their own. Body physiology features, hand-built EEG features, four frozen EEG foundation models, Riemannian geometry, a tiny EEG network and a small raw multimodal network. We standardize each family's scores and take the plain average, with no learned weights. [click] That gives 0.61, four points above Ridge, and seven people in ten improve. It works because body and brain predictions barely correlate, so each family adds information. [click] Fine-tuning large EEG foundation models, thirteen million parameters on 228 people, did worse: 0.52 to 0.55.

## 11. Locked test sets (Mathias, 25 s)

Then we opened the locked test sets, once. [click] The gain holds on new people, 0.59 against 0.56, [click] and on new videos, 0.67 against 0.63. [click] On the small set where both are new, only thirty people, the stack scores 0.55 against 0.57 for Ridge. We report that too.

## 12. What it means (Mathias, 35 s)

What does this mean in practice? A single ten-second clip is still too noisy for an alarm. In an offline simulation with Ridge, averaging ten clips of the same state, close to two minutes, lifts the score to 0.68 to 0.70. [click] So the right product is a trend over one to two minutes instead of a second-by-second alarm. Ashley will close with what this means for HABS.

## 13. For HABS (Ashley, 50 s)

Here is what HABS can use tomorrow. First, an evaluation protocol: unseen people, unseen content, locked test sets and negative controls that land at chance, ready to reuse on new datasets. Second, the signals that matter: nine skin-conductance features reach 0.56 on their own, and with EEG delta they carry most of the signal. Third, a model recipe: fine-tuning EEGPT cost fifty-two times the GPU time of its frozen version and scored lower, so freeze, keep models small, and average them. And fourth, a data fix: the ECG lead was inverted in 97 percent of raw traces. Our code, aggregates and paper are public.

## 14. Next (Ashley, 40 s)

The next step goes back to the patients who cannot speak. [click] In a young child, acute pain mixes nociception, the injury signal, with fear and distress, and today's monitors struggle to separate them. [click] Our data, in healthy adults, show what distress alone does, with no pain at all: early delta, late sweat, a slower heart with a flat PR segment, and in fear, a stronger coupling into sweat. [click] The hypothesis to test with clinicians: does this profile separate distress without pain from standard painful procedures in children?

## 15. Thank you (Ashley, 15 s)

A ten-second window can reveal a response. It cannot yet justify an alarm. Defining that limit is what a real monitor needs. Thank you.

## Backup slides for questions

- **Is the label really stress?**: The label captures self-reported unpleasant, activated moments. 89 percent name a negative emotion first. It measures brief threat appraisal rather than sustained clinical stress.
- **What does the model pick up?**: If asked whether we decode the person or the video: within the same clip, ranking viewers drops to 0.525, so much of what transfers is the shared response to the clip. The pre-clip score of 0.537 fits carryover between trials.
- **All model scores**: All scores are within-person ROC-AUC on 208 eligible development participants, out of 314 adults, with unseen people and unseen themes and a strict 10-second window.
- **Will it hold over time?**: Longitudinal: 169 people came back one week later. Personalization still lowered accuracy at 40 labeled trials. The brain-to-heart gain vanishes against a strong body model.
