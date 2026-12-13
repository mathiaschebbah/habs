# Can physiological sensors detect acute stress over 10 seconds?

**Team 12 — Université Paris-Saclay × HABS Neuro-AI Hackathon**  
Mathias Chebbah, Aurélien Saint-Grégoire, Ashley Russo · Mentor: Andrew Jeyathasan

**Paper:** [paper/submission_paper.pdf](paper/submission_paper.pdf) ([LaTeX source](paper/submission_paper.tex))

## Key findings (strict causal `[-3, 10) s` window, unseen people × unseen videos)

- **10-second organ sequence:** Cortical delta rise and occipital alpha drop occur in `< 1 s`, heart rate slows (vagal braking, `~5 ms` RR lengthening) and breathing dampens in `1–3 s`, and skin conductance (EDA) climbs late in `4–10 s`. Short-term HRV (`RMSSD`), PR, QRS, T-wave, and rate-adjusted QTc stay flat.
- **Emotion overlap & JEPA coupling:** All seven emotions overlap completely in 2D t-SNE (`15.0%` 15-NN purity vs `14.3%` chance) and in 12-pair multimodal JEPA latent space (Linear CKA `p = 0.11–0.79`, ARI `<= 0.002`). One coupling shift replicates on 62 unseen subjects: acute fear strengthens `{EEG, ECG, breathing} -> EDA` coupling (`+0.046` to `+0.050` vs neutral).
- **Tabular vs multimodal deep learning:** On the 284 engineered tabular features alone, tightly regularized `Ridge` leads (`0.566` within-person ROC-AUC, Macro-F1 `0.54`), while full-weight fine-tuning of EEG foundation models (`13M` params, `0.520–0.555`) or large raw peripheral encoders (`0.525–0.541`) overfits. Combining full-rank frozen EEG foundation probes (`0.588`), compact raw-EEG/multimodal CNNs (`0.573` / `0.564`), causal Riemannian geometry (`0.563`), and peripheral physiology by equal-weight late z-averaging reaches **`0.606 [0.591, 0.621]`** (Macro-F1 `0.56`, paired gain **`+0.040`** over `Ridge`), replicated on locked unseen-person (`0.587`, `+0.025`) and unseen-video (`0.667`, `+0.035`) holdouts (`test_new_both`: `0.554`, `n = 30`).
- **Clinical horizon:** Averaging over 1–2 minutes lifts discrimination to `0.68–0.70`, and the clean emotional-stress profile provides a control for isolating pure physical nociception in pediatric monitoring.

## Repository layout

```text
paper/
  submission_paper.tex          # English manuscript
  submission_paper.pdf          # Compiled PDF
  figures/fig1..fig5_*.pdf      # The 5 paper figures
results/                        # 7 verified public aggregate JSON files backing Figs 1, 3, 4, 5
scripts/build_figures.py        # Regenerates Figs 1, 3, 4, 5 deterministically from results/*.json
src/habs_stress/                # Core zero-leakage splits, CV protocol, and feature helpers
experiments/                    # 6 final experiment pipelines (tabular, raw GPU, 6-family stack, FT, JEPA)
tests/test_reproduce.py         # Protocol, aggregate integrity, and figure reproduction tests
slides/                         # Grand final deck (tools/build.py builds it from results/*.json)
video/                          # 10-minute presentation video (Remotion)
```

## Reproduce figures, tests, and PDF

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
python scripts/build_figures.py
pytest -q
```

To recompile the PDF (requires `pdflatex` with `lmodern`, `microtype`, `booktabs`, `hyperref`):

```sh
cd paper && pdflatex submission_paper.tex && pdflatex submission_paper.tex
```

Running the raw-signal experiments under `experiments/` requires authorized access to the HABS recordings ([dataset access](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion)). Private subject-level tables are not stored in this repository.
