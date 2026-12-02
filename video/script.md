# Ten seconds · narration script

English narration of the Team 12 video, 10:00. 1366 words, voice ElevenLabs "George" (eleven_v4, sped up ×1.06). Each heading gives the scene's start time in the final video. The source of truth is `script.json`.

## 00:00 · Cold open

A newborn cannot tell you it hurts. A sedated patient in intensive care cannot tell you they are in distress. Yet their bodies still respond. The brain changes its rhythm. The heart changes its pace. The skin starts to sweat. So we asked a narrower question, in healthy adults. With only ten seconds of these signals, can you tell that someone is in acute stress?

## 00:32 · Title

We are Team 12, at the Paris-Saclay HABS Neuro-AI Hackathon. This is Ten Seconds.

## 00:45 · The question and the short answer

In the lab, emotion decoding often looks accurate. With new people in new situations, the accuracy often collapses. Do these signals carry information about acute stress in people a model has never seen? We split it into three parts. Which organs respond, and when? Are there different types of stress? And how well can a model detect it? Our short answer, before the details. On average, the body responds clearly and in order. For one person and one clip, detection stays barely above chance.

## 01:20 · The HABS dataset and the stress label

HABS recorded 314 healthy adults watching short video clips, with 62 channels of EEG, the electrocardiogram, skin conductance and breathing. That gives 22,974 clean trials of ten seconds, across 84 video themes. After each clip, people rated how unpleasant and how activated they felt, from 1 to 9. We call a trial stressful when it is clearly unpleasant and clearly activating. Valence 4 or less, arousal 6 or more. That is about one trial in four.

## 01:57 · The first objection

Our first results came quickly, and they looked exciting. Then Aurélien, who brings the clinical side of our team, sent back a list of objections. The first one was blunt. Without a check, anyone could say we had no stressed people until proven otherwise. So we checked. In 89 percent of these trials, people named a negative emotion first, mostly anger, fear, disgust or sadness. The label captures unpleasant, activated moments. Whether that is clinical stress is a question we come back to.

## 02:30 · Rebuilding the method

His other points reshaped the method. A one-second slice holds barely one heartbeat, so we compare a three-second baseline with the first and second half of each clip. We drop the two seconds after the clip, when the rating screen can appear. We delineate every heartbeat, wave by wave. Ashley mapped the literature on fast responses onto our sensors. That gives 284 features, all measured inside the ten seconds. And every model is tested on people and video themes it has never seen.

## 03:03 · Question 1: which organs respond, and when?

First question. Which organs respond, and when? The body answers in order. Within one second, the brain reacts, and slow delta waves rise over the center of the scalp. Between one and three seconds, the heart slows and breathing gets shallower. Sweat comes last, between four and ten seconds. Then a control. Viewers who stayed calm during clips that distressed most people showed no cardiac slowing and no sweating. Alpha waves at the back of the head dropped in both groups. Alpha follows attention. The heart and the skin follow what people report feeling.

## 03:44 · The heart's verdict

Then the heart, where the data fought back. In 97 percent of trials, the ECG lead was inverted, so waveform measures were wrong until we corrected the polarity. We then tested twelve cardiac markers. One effect is real. The interval between two beats grows by about five milliseconds. That is the vagus nerve braking the heart. The PR segment, the QRS duration and short-term heart-rate variability stay flat. QT and corrected QT seemed to move, until we adjusted for the slower heart rate. Over ten seconds, we see a vagal brake, and no measurable sympathetic signature.

## 04:25 · Question 2: are there different types of stress?

Second question. Are there different types of stress? On average, yes. Fear engages every sensor. Disgust slows the heart without sweat. Sadness stays almost silent. But averages hide the single trial. On a t-SNE map of 4,900 trials, the seven emotions land on top of each other. Around any trial, 15 percent of its neighbours share its emotion, against 14.3 percent by chance. The differences are real across thousands of trials, and lost in the noise of a single clip.

## 05:03 · Question 3: can a model detect stress in someone new?

Third question. Can a model detect stress in someone new? On 228 people and 66 video themes, we compared six families of classic models with deep networks on EEG waveforms, including pretrained foundation models. All of them beat chance, and all of them stay modest. The best tabular model is also the simplest. A Ridge model that predicts valence and arousal from the signals reaches an A-U-C of 0.57, where chance is 0.50, and a macro-F1 of 0.54. A shallow random forest reaches 0.56, and the deep EEG models land at the same level. Their confidence intervals overlap.

## 05:51 · Trying to break 0.57

Is 0.57 real? We tried to break it. Making any model more complex lowers its score. A random forest drops from 0.56 to 0.53 when its trees grow without limit. Three controls that should know nothing, the signal before the clip, the trial's position in the session, and shuffled labels, all stay near chance. Scrambling one sensor at a time shows where the signal lives. EEG delta waves and sweat carry most of it. Nine sweat features alone reach 0.56. The heart alone scores 0.51. Its slowing is real, but too small to flag one clip. Removing all 35 ECG waveform features costs nothing.

## 06:38 · Why simple models hold up best

Why do simple models hold up best? The part of the signal that transfers between people is mostly additive. A little more sweat, a little more delta, a slightly slower heart. And the noise from one trial to the next is large. For about one participant in five, ratings and the brain-and-body response do not move together at all. With that much noise, a complex model memorizes the people it trained on. Sensors drift too. One week later, sweat alone loses about four points, while EEG holds. And retraining on a newcomer's first 40 trials still does worse than the generic model.

## 07:19 · Two clocks, and what time buys

Ten seconds also sits between two biological clocks. It is too long for the brain, which appraises a scene in under a second. It is too short for the body. Heart-rate variability cannot settle, and sweat has barely started. It also explains the slower heart. A short aversive clip triggers an orienting reflex, while sustained stress or pain usually speeds the heart up. So our clips probe brief threat appraisal more than clinical stress. Time helps. In an offline simulation, combining ten clips, close to two minutes, lifts the A-U-C from 0.57 to about 0.68.

## 08:00 · Perspective: pediatric pain

Back to the newborn. In a young child, acute pain mixes two layers. Nociception, the injury signal coming from the tissues. And an emotional layer of fear and distress. Current monitors cannot separate them. Our adult data describe what emotional stress alone does, with no pain at all. Early delta, late sweat, and a vagal brake with a flat PR segment. That profile could serve as a control in pediatric pain research. Whether it can isolate pain must now be tested in children, comparing distress without pain against standard painful procedures.

## 08:39 · How we got here

How did we get here? What confused us most were results that looked too good. Our first attempts to predict the heart from earlier brain activity looked strong, because an encoder could see the future and the model had already seen the video themes. Once we closed those leaks, the brain cut the forecast error by a tenth of a beat per minute over a simple body model, and by nothing over a stronger one. What took longer than expected was not training models. It was keeping training and testing apart. AI coding agents wrote most of our analysis code and made this pace possible. They also introduced leaks, like centering each person's data on all their trials, test trials included. Checking every number stayed our job. Our biggest lesson is that evaluation rigor matters more than model size. With four more weeks, we would move to continuous recordings, build a change detector with a measured delay and false-alarm rate, and draft a pediatric protocol with clinicians.

## 09:40 · Closing

Ten seconds can reveal a response. It cannot yet justify an alarm. We are Team 12. Mathias, Aurélien and Ashley, with our mentor, Andrew Jeyathasan. Our code, results and paper are public. Thank you.
