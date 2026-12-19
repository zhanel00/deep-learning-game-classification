# Какие скрипты когда запускать

Коротко: **ноутбук `notebooks/experiment_demo.ipynb` — основной файл.** Обучение, оценка и все графики делаются в нём. Скрипты в `scripts/` нужны в трёх случаях:
- собрать новые картинки из видео;
- воспроизвести то, что уже сделано;
- обработать фото с телефона (это privacy, уже готово).

Все команды запускаются из папки `C:\dssc\data\train_data` (в манифестах пути `data/raw/...`) через `C:\dssc\.venv\Scripts\python.exe`.

Статусы в таблицах:
- **сейчас** — нужно при добавлении данных;
- **готово** — уже выполнено, повторять не нужно;
- **история** — воспроизводит прошлые результаты;
- **финал** — только для закрытого test set после тега `test-set-v1`.

## 1. `scripts/1_data` — данные

| Скрипт | Что делает | Вход → выход | Когда | Статус |
|---|---|---|---|---|
| `collect_youtube.py` | Берёт кадры из видео YouTube, скачивая только нужные ~5-секундные сегменты (не всё видео). Отсекает моды по названию, тёмные кадры и pHash-дубли. | `configs/*.csv` (`class,youtube_url`) → `data/raw/<class>/yt<id>_<t>s.jpg` + `data/<имя>_manifest.csv` + `data/<имя>_videos.csv` | Когда нужны кадры с YouTube (катсцены Oblivion) | **сейчас**, если YouTube |
| `extract_video_frames.py` | Берёт кадры из видео, которые ffmpeg может открыть: свой файл `.mp4` или прямая ссылка (трейлер Steam). 1 кадр в `--step` секунд, без тёмных кадров и дублей, не больше `--max-frames`. | CSV `class,video_url,source,source_id,title` → `data/raw/<class>/vid<id>_<t>s.jpg` + манифест | Когда есть своё видео (запись катсцены) | **сейчас**, если своё видео |
| `make_pilot_split.py` | Делит веб-данные на train / val / gap по группам (видео, куски по 15 мин). | все `data/*_manifest.csv` → `pilot_split_v2.csv` | Уже сделано. Повторный запуск даёт побайтно тот же файл (проверено 18.12). | история |
| `make_cache.py` | Уменьшает картинки до 448 px (JPEG 95) для быстрого обучения. | `pilot_split_v2.csv` → `cache_448/` + `pilot_split_v2_cache.csv` | Уже сделано. Новые картинки кэширует `build_data.build_split()`. | история |
| `dedup_and_split.py` | Планируемый **финальный** split. pHash-кластеры внутри train, удаление кадров, похожих на test, правила `configs/split.json`. Перераспределяет **все** данные заново. | манифесты + `--test-dir` → `data/split.csv` | Только для финала, после тега `test-set-v1`: он читает test-фото | финал |
| `make_provenance.py` | sha256, время EXIF и размер фото с телефона. GPS не пишет. | `phone_originals` → `phone_work/provenance.csv` | Только при новых фото с телефона | готово |
| `select_phone_dev.py` | Делит фото с телефона на dev и test по сериям снимков. | `phone_redacted` + provenance → `phone_split.csv` | Один раз. Повторять только до тега test-set-v1. | готово |
| `make_tracker_labels.py` | Таблица разметки фото для Google Sheet. | provenance → `tracker_labels.csv` | Один раз | готово |

## 2. `scripts/2_privacy` — фото с телефона

| Скрипт | Что делает | Статус |
|---|---|---|
| `redact_uid.py` | Поворачивает фото, удаляет весь EXIF (с ним GPS), размывает UID и ники. Пишет в `phone_redacted`. | готово (повторять только для новых фото с телефона) |
| `check_orient.py` | Проверяет автоповорот по ручной разметке, пишет `rotation_log.csv`. | готово |
| `make_uid_review.py` | Записывает мой ручной просмотр UID в `uid_review.csv`. | готово |
| `rotation_sheet.py` | Делает контактный лист повёрнутых фото в `private/review/` (только локально). | готово |

К новым обучающим данным эта папка отношения не имеет: фото с телефона в train не попадают никогда.

## 3. `scripts/3_train` — обучение без ноутбука

| Скрипт | Что делает | Когда | Статус |
|---|---|---|---|
| `train_cmp.py` | Обучает одну модель из командной строки. Тот же `training.train_model`, что и в ноутбуке. | Если удобнее обучать из терминала | по желанию |
| `run_cmp.py` | Очередь сравнения 8 моделей (lr search + 3 seeds) + CLIP + таблица. Готовые прогоны пропускает. | Уже сделано (~сутки GPU) | история |
| `run_tune.py` | Очередь тюнинга ConvNeXt-T, один фактор за раз. | Уже сделано | история |
| `clip_eval.py` | CLIP zero-shot и linear probe. | Уже сделано | история |
| `redev.py` | Пересчитывает dev-вероятности по сохранённым весам (после поворота фото). | Только если менялись dev-фото | история |

Пауза и продолжение очередей: `tools/pause_*.bat`, `tools/resume_*.bat`. Запуск Jupyter: `tools/start_jupyter.bat`, Trackio: `tools/start_trackio.bat`.

## 4. `scripts/4_analysis` — таблицы и графики

| Скрипт | Что делает | Статус |
|---|---|---|
| `compare_models.py` | Таблица сравнения моделей, paired group bootstrap, 4 графика → `outputs/models/` | история (ноутбук читает готовые файлы) |
| `tune_compare.py` | Таблица тюнинга → `outputs/tuning/` | история |
| `count_flops.py` | GMACs моделей → `gflops.json` | история |
| `gap/gap_*.py` | Анализ доменного разрыва на пилотной модели v3c: ошибки, статистики пикселей, искажения, эмбеддинги, Grad-CAM → `outputs/gap/` | история (для отчёта). `e1_gradcam.jpg` содержит dev-фото и лежит только в `private\` |

## 5. Заменяет ли ноутбук `dedup_and_split.py`?

Для добавления данных — да. Это сделано в `src/build_data.py`, раздел 2.1 ноутбука.

- `register_folder(...)` копирует картинки в `data/raw/<class>/` и дописывает их в `data/extra_manifest.csv`. Он подходит для папки скриншотов.
- `build_split()` (при `REBUILD_DATA = True`) читает **все** `data/*_manifest.csv`. Поэтому манифест от `collect_youtube.py` или `extract_video_frames.py` подхватывается сам, если имя файла кончается на `_manifest.csv`.
- Замороженный `pilot_split_v2.csv` не меняется. Новые строки распределяются так (код в `build_split`):
  - новая группа → **train**;
  - новая картинка из уже существующей train-группы → train;
  - новая картинка из val-группы или из 15-минутного куска рядом с val-куском → **gap** (не используется);
  - точный дубль (sha256) уже имеющейся картинки → отброшен;
  - почти-дубль (pHash, Хэмминг ≤ 8 из 64) любой картинки из web val/gap или **фото из dev** → отброшен.
- Итог: **val и dev остаются прежними**, новые данные попадают только в train. Новую модель можно честно сравнить со старой. Test не читается.

`dedup_and_split.py` нужен позже, для финального split: он перетасовывает val и проверяет пересечения с test. Его числа нельзя напрямую сравнивать с текущими.

## 6. Как добавить карты Baldur's Gate 3

**Откуда брать.** Подходят только веб-картинки или кадры из самой игры. **Фото экрана на телефон не подходят:** такие фото — это домен test.
- Лучше всего свои скриншоты из игры: в Steam клавиша **F12**, файлы в `Steam\userdata\<id>\760\remote\1086940\screenshots`. На Steam Deck: Steam + R1, потом скопировать с Deck. Открой карту (M), мини-карту, карту региона, разные акты. Так получится тот же интерфейс, что на фото.
- Карты с вики (bg3.wiki, fandom) часто склеенные и «чистые», без интерфейса игры. Брать можно, но в отчёте указать источник и лицензию (bg3.wiki — CC BY-NC-SA).

**Шаги.**
1. Сложи файлы в `C:\dssc\data\new_images\bg3_maps\` (подпапки можно).
2. В ноутбуке, раздел 2.1:
   ```python
   build_data.register_folder(r"C:\dssc\data\new_images\bg3_maps", cls="baldurs_gate_3",
                              source="bg3_own_maps", group="bg3_maps:own_2026-12")
   ```
   - `source` — короткое имя источника: его видно в таблицах по источникам. Для своих скриншотов, например, `bg3_own_maps`, для вики — `bg3_wiki_maps`.
   - `group` — одно имя на набор очень похожих кадров (одна сессия скриншотов, один регион). Сейчас все новые группы идут в train, поэтому group пригодится для финального split: похожие кадры не разъедутся по train и val. Если папок несколько (акт 1, 2, 3), вызови функцию для каждой со своей группой: `bg3_maps:act1` и так далее.
3. `REBUILD_DATA = True`, `TRAIN = True` → Run All. Ноутбук напечатает, сколько картинок добавлено и сколько отброшено как дубли.

Сколько: 100–300 разных карт уже заметны. Самый маленький класс сейчас — 196 картинок.

## 7. Как добавить катсцены Oblivion

**Версия игры.** Бери ту же версию, что на фото с телефона (оригинал 2006 или Remastered 2025: выглядят очень по-разному). Без модов.

### Вариант A (лучше): своя запись
Запиши катсцены сама: Xbox Game Bar (**Win + Alt + R**) или запись Steam. Файлы `.mp4` положи в `C:\dssc\data\new_videos\oblivion\`. Риска по ToS нет.

1. Создай `C:\dssc\data\train_data\data\oblivion_cutscene_videos.csv`:
   ```
   class,video_url,source,source_id,title
   oblivion,C:/dssc/data/new_videos/oblivion/cutscene01.mp4,own_capture,own:obl_cut01,Oblivion cutscene 01
   oblivion,C:/dssc/data/new_videos/oblivion/cutscene02.mp4,own_capture,own:obl_cut02,Oblivion cutscene 02
   ```
   В `source_id` используй разные имена. Все кадры одного видео станут одной группой (`group = source_id`), а длинное видео делится на куски по 15 минут.
2. Из `C:\dssc\data\train_data`:
   ```powershell
   C:\dssc\.venv\Scripts\python.exe ..\..\repo\scripts\1_data\extract_video_frames.py --videos data\oblivion_cutscene_videos.csv --out-dir data/raw --manifest data\oblivion_cutscenes_manifest.csv --step 3 --max-frames 60
   ```
   1 кадр в 3 секунды, не больше 60 с видео. **Всегда указывай новый `--manifest`**: файл перезаписывается, а по умолчанию это `frames_manifest.csv` с трейлерами Steam.

### Вариант B: видео с YouTube
⚠ YouTube ToS запрещают скачивание без их кнопки «скачать». Источник помечается `source=youtube`, и этот риск надо назвать в отчёте.

1. Создай `C:\dssc\repo\configs\youtube_extra.csv`:
   ```
   class,youtube_url
   oblivion,https://youtu.be/<id катсцены>
   ```
   Только **новые** видео, без фейскама и оверлеев.
2. Из `C:\dssc\data\train_data`:
   ```powershell
   C:\dssc\.venv\Scripts\python.exe ..\..\repo\scripts\1_data\collect_youtube.py --list ..\..\repo\configs\youtube_extra.csv --videos data\youtube_extra_videos.csv --manifest data\youtube_extra_manifest.csv --per-class 150 --cap 200
   ```
   `--per-class 150` — сколько кадров на класс со всех видео списка (делится пропорционально длительности). **Не используй файлы по умолчанию** `youtube_videos.csv` / `youtube_frames_manifest.csv`: скрипт их перезапишет, и уже собранные кадры пропадут из манифеста. Группа ставится сама: `youtube:<id>:<номер 15-минутного куска>`.

### Дальше для обоих вариантов
Ноутбук → `REBUILD_DATA = True`, `TRAIN = True` → Run All. Новый манифест подхватится сам. Регистрировать кадры через `register_folder` **не нужно**: они уже в манифесте.

## 8. Чего не хватает на этом ПК
- **ffmpeg** нужен обоим видео-скриптам. На этом ПК его нет: прошлые кадры собирали на другом компьютере.
- **yt-dlp** нужен `collect_youtube.py`, в `.venv` его нет.

Поставлю только с твоего разрешения: `pip install yt-dlp` в `.venv`, ffmpeg через `winget install Gyan.FFmpeg`.

Скрипты сбора Steam, Fandom и пресс-китов (`collect_steam_*` и др.) на этом ПК тоже отсутствуют. Они не нужны: эти данные уже собраны, а новые картинки добавляются через `register_folder`.
