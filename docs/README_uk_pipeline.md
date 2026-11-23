# Coil Winding Vision Project

Проєкт призначений для накопичувального опрацювання тестових відео намотування котушки, стандартизації журналу експериментів, оцінювання параметрів знімання, вибору оптимальної конфігурації камери та підготовки першого алгоритму детекції аномалій.

## Найближчий практичний конвеєр

```text
таблиця тестів -> стандартизація -> інвентаризація відео -> якість кадрів -> ROI -> tracking
```

## Як почати

1. Покладіть сирі відео у `data/raw_videos/day01_camera_setup/` або `data/raw_videos/day02_motor_speed/`.
2. Покладіть вашу початкову таблицю тестів у `data/metadata/test_log_raw.xlsx` або `data/metadata/test_log_raw.csv`.
3. Встановіть залежності:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

4. Запустіть перші скрипти:

```bash
python src/data/standardize_log.py \
  --input data/metadata/test_log_raw.xlsx \
  --sheet D1_T1 \
  --output data/metadata/test_log_standardized.csv \
  --plan-output data/metadata/test_plan_reference_day01.csv \
  --interactive
  
python src/data/video_inventory.py --video-root data/raw_videos --output data/metadata/video_inventory.csv
python src/data/link_metadata.py --log data/metadata/test_log_standardized.csv --inventory data/metadata/video_inventory.csv --output data/metadata/test_log_linked.csv
python src/data/extract_keyframes.py --metadata data/metadata/test_log_linked.csv --output-root data/frames/selected_keyframes --frames-per-video 7
```

5. Прототип трекінгу дроту в пазу котушки (смуга `--band-y` — рядки між тілом котушки і кінчиком сопла):

```bash
python src/tracking/wire_tracker.py \
  --video "data/raw_videos/day01_camera_setup/D01_T02_15cm/IMG_9531 3.mov" \
  --video-id D01_T02_15cm_003 --band-y 560 645
```

Додатково `--nozzle-band-y 700 760` вмикає перевірку «дріт проти сопла» (кут відставання).

6. Еталонні скрипти за формулами дипломної роботи (відповідність формул і коду — `docs/thesis_equation_map.md`):

```bash
python src/utils/system_params.py
python src/vision/gap_detection.py --image <frame.png> --roi X0 Y0 W H --k 0.02 --d-wire 0.2 --g-max 0.042
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
```

Результати трекера: `outputs/tables/wire_track_<id>.csv` (по кадрах), `wire_layers_<id>.csv` (по шарах), `wire_events_<id>.csv` (аномалії), графік і оверлей у `outputs/figures/`.

## GitHub інтеграція

```bash
git init
git add README.md requirements.txt environment.yml config src docs templates .gitignore
git commit -m "Initial coil winding vision project structure"
```

Сирі відео бажано не додавати у Git. Для них можна пізніше використати Google Drive, OneDrive або Git LFS.
