# Next steps

## 1. Moving results to a regular Claude chat for thesis writing

Claude Code (this tool) is where the numbers are produced. The thesis text is written in a Claude chat. The bridge between them is **one folder generated from the code**, so the chat never works from numbers retyped by hand.

### 1.1 Build the pack (each time the results change)

```bash
cd <project folder>
.venv/bin/python scripts/make_thesis_pack.py
```

This writes `thesis_pack/` and `thesis_pack.zip`, about 30 files and 2.6 MB. `00_START_HERE.md` is the brief. Its source is [docs/thesis_brief.md](thesis_brief.md). Edit the source, not the copy, then rebuild.

### 1.2 Create a Claude Project (once)

1. Go to claude.ai → **Projects** → **Create project**. Name it, for example, "Master thesis – wire displacement CV".
2. Under **Project knowledge**, upload:
   * everything from `thesis_pack/`: `00_START_HERE.md`, `report_experiments.md`, `docs/`, `tables/`, `figures/`. Upload the files themselves; the zip is only for backup or sending;
   * the current thesis text, `description_video_gap_detection_coil_winding.docx`;
   * the main source PDFs: Sun et al. 2023 (`applsci-13-01480-v2.pdf`) and the other papers you cite from `sources/`.
3. In **Project instructions**, paste:

   ```text
   You help me write my master's thesis «Система комп'ютерного зору для контролю зміщення дроту в процесі
   намотування котушок». Write the thesis text in Ukrainian, academic style, master's research level.
   Facts and numbers: use ONLY 00_START_HERE.md, report_experiments.md and the files in tables/ and figures/.
   After every number give its source file in brackets, e.g. [summary.csv]; I remove them at the end.
   Keep the equation numbering of the thesis docx (1)-(76); new equations continue from (77).
   If a number or experiment is missing, write «TODO: …» instead of inventing it.
   Do not invent references; cite only the PDFs in project knowledge, or mark «TODO: джерело».
   ```

### 1.3 Working in the chat

* Use **one chat per chapter or section**, for example "Розділ 3. Методика", "Розділ 4. Експериментальні результати". Long chats lose precision.
* Start each chat with a concrete request, for example: *"Напиши підрозділ 4.2 «Валідація на синтетичних даних» за розділом 4 файлу 00_START_HERE.md і таблицями tracker_sweep.csv, profile_sweep.csv. Додай опис рисунків tracker_sweep.png і profile_sweep.png."*
* Copy the finished text into your Word file yourself. Keep the Word file as the master copy. Upload a new version to the project when a chapter is done.
* **When the code produces new results:**
  1. Rebuild the pack.
  2. In project knowledge, **delete the old files** and upload the new ones. Otherwise Claude sees both versions.
  3. Tell the chat: "results were updated, re-check the numbers in section X".
* **When writing needs a new calculation or figure**, bring the request back to Claude Code, for example: "the chat needs a figure of lag vs slot position for all three videos". Then rebuild the pack.
* Do not upload raw videos or full per-frame track CSVs. The chat does not need them, and they use up the context.

## 2. Adding everything to GitHub

The repo is already initialised (`git init`, branch `master`, nothing committed). `.gitignore` already excludes:
* the raw videos, `outputs/` and `.venv/`;
* the private Excel log, `data/metadata/` and the full per-frame tracks;
* `thesis_pack/`.

What *is* included, about 5 MB:
* the code, tests and docs;
* the synthetic demo video;
* `results/experiments/`, with simplified tracks and `DATA_GUIDE.md`;
* `data/public/lab_test_log.csv`, the simplified log.

Your results live in a **folder** (`results/experiments/`) rather than a branch. A visitor sees them straight away on the main page, and `coilcv.py demo` works without switching branches.

### Steps

1. **Decide the visibility.** Start **private**. Make it public after your supervisor agrees that the lab data and machine parameters can be shown.
2. **Add a licence.** MIT is the common choice for thesis code. Add it on GitHub after the repo is created (Add file → Create new file → `LICENSE` → choose a licence template), or ask Claude Code to add it.
3. **Check what will be committed:**

   ```bash
   git status
   ```

   ```bash
   git add -n . | less
   ```

4. **Commit and create the repo.** The GitHub CLI is already logged in on this Mac.

   ```bash
   git add .
   ```

   ```bash
   git commit -m "coilcv: wire displacement tracker, thesis gap method, synthetic validation, setup assessment"
   ```

   ```bash
   gh repo create coilcv --private --source . --remote origin --push
   ```

5. **Check on github.com:**
   * the README shows;
   * `results/experiments/report.md` shows the figures;
   * `examples/demo/videos/synthetic_stall.mp4` is there.
6. **Mark the interim version:**

   ```bash
   git tag v0.1-interim && git push origin v0.1-interim
   ```

7. **Later:** make one commit per logical change (`git add -A && git commit -m "..." && git push`). Re-run `python coilcv.py demo` and the tests before each push.

Optional: a short **real** demo clip. Cut about 10 s around the systematic defect from T02_003 (30–33 s, crop with the nozzle), keep it under 10 MB, and add it to `examples/demo/videos/` with a row in `examples/demo/setup.csv`. Ask Claude Code to do it once you agree to publish that footage. For full-length videos, use a GitHub Release asset or Zenodo, not the repo.

## 3. Research and writing steps

1. **Interim draft structure.** Ask the chat to propose a structure from `00_START_HERE.md`:
   * introduction and problem statement;
   * review: winding defects, CV methods, Sun et al.;
   * method: system parameters, gap method, tracker;
   * synthetic validation;
   * experiments (experimental stage);
   * setup recommendations;
   * conclusions.
2. **Systematic defect.** Check its cause against the machine program: looseEndRots, the layer start position, the dwell at the flange. If one more run with a changed parameter is ever possible, it is the strongest experiment for the thesis.
3. **T03.** Analyse the remaining usable video (`coilcv.py roi` and then `assess`), so 4 videos support the result.
4. **Independent check of the scale k.** Measure the real slot width or the finished coil length with a caliper.
5. **Profile view.** If any recording becomes possible, the profile view at k ≈ 0.02 mm/px is the experiment that validates the gap method on real data. Until then, the thesis states that the gap method was validated on synthetic data only (section 7 of the brief).
