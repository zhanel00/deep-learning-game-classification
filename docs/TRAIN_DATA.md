# Обучающие данные: сбор, дедупликация, split

Источники: Steam (скриншоты + трейлеры), Fandom-вики, пресс-киты. Каждый шаг запускается и проверяется отдельно:

```bash
pip install requests pillow numpy scipy      # pHash: build_data.phash (same as imagehash.phash)      # numpy >= 2.0 (нужен np.bitwise_count); brew install ffmpeg
# 1. списки URL
python scripts/collect_steam_urls.py      --out data/train_urls.csv
python scripts/collect_fandom_urls.py     --out data/fandom_urls.csv
python scripts/collect_steam_trailers.py  --out data/videos.csv
python scripts/presskit_helpers.py page   --url <...> --class <...>    # или: folder --dir <распакованный zip>
python scripts/collect_youtube.py --list configs/youtube_videos.csv     # дописывает в data/videos.csv, см. риск ToS ниже
# 2. картинки и кадры
python scripts/download_images.py --urls data/train_urls.csv  --manifest data/steam_manifest.csv
python scripts/download_images.py --urls data/fandom_urls.csv --manifest data/fandom_manifest.csv
python scripts/download_images.py --urls data/presskit_urls.csv --manifest data/presskit_manifest.csv
python scripts/extract_video_frames.py --videos data/videos.csv --manifest data/frames_manifest.csv
# 3. дедуп и split по источнику
python scripts/dedup_and_split.py --test-dir test_set/images   # манифесты по умолчанию:
#   data/steam_manifest.csv data/fandom_manifest.csv data/frames_manifest.csv
#   data/presskit_manifest.csv data/presskit_frames_manifest.csv data/youtube_frames_manifest.csv
```

В git: `scripts/`, `configs/`, `data/train_urls.csv`, `data/split.csv`, `data/dedup_report.csv`.
В `.gitignore`: `data/raw/`.

## Шаг 1. `collect_steam_urls.py`

- `appdetails?appids=<id>&l=<lang>&filters=screenshots` отдаёт JSON, берём `screenshots[].path_full` (1920×1080).
- Языки перебираем, потому что для многих игр магазин отдаёт локализованные скриншоты (другой UI). Для Persona 3 Reload это 10 → 32 картинки, для Metaphor 21 → 40.
- Точные дубли по имени файла (`ss_<hash>.jpg`) отсекаются сразу, `?t=...` в URL игнорируется.
- Пауза 1.5 с: у `appdetails` неофициальный лимит ~200 запросов / 5 мин. robots.txt магазина `/api/` не запрещает.
- **Альтернатива:** SteamGridDB, IGDB API (нужен ключ Twitch), скрейпинг HTML страницы. Store API выбран как официальный, без ключа, и каждая картинка имеет стабильный URL (источник для отчёта).

## Шаг 1b. `collect_fandom_urls.py` (Fandom-вики)

- MediaWiki API: `generator=categorymembers` + `prop=imageinfo` за один запрос даёт файлы категории с размером. Пагинация через `continue`.
- Фильтр «похоже на скриншот»: ширина ≥ 1000 и пропорции 1.6–1.85 (16:9, 16:10). Так отсекаются иконки, портреты, сплэш-арты.
- robots.txt Fandom разрешает `/api.php?action=`. `page_url` у каждой картинки нужен для атрибуции.
- Проверено 14.12: Genshin даёт ~830 кандидатов (Location Images, Screenshots, Domain/Enemy Screenshots, лимит 400 на категорию), HSR ~900 (Location Context Images by Area, 80 подкатегорий).
- **Осторожно:** на вики часто скриншоты *без HUD* (а на тестовых фото HUD обычно есть). Это ещё один сдвиг, его стоит упомянуть в отчёте. Часть Location Context картинок может содержать нарисованные метки. Пролистай глазами.

## Шаг 1c–2b. Видео: `collect_steam_trailers.py` + `extract_video_frames.py`

- Steam отдаёт трейлеры как HLS (`.m3u8`), ffmpeg читает его по URL без скачивания всего файла. Скрипт работает и с локальным файлом: впиши путь в колонку `video_url`.
- Против почти-дублей: 1 кадр каждые `--step` с; кадр выбрасывается, если pHash ≤ 12 от любого уже взятого кадра этого видео; `--max-frames` берёт кадры равномерно по времени.
- Тёмные и однотонные кадры (затемнения, логотип на чёрном) отсекаются по средней яркости и контрасту.
- **Все кадры одного видео получают `group = source_id`**, и split кладёт видео целиком в одну выборку. Иначе соседние кадры одной сцены попали бы и в train, и в val.
- Фильтр модов (`MOD_WORDS`: mod, ENB, ReShade, overhaul…) работает по названию для любого неофициального видео. Официальные трейлеры Steam модов не содержат. Видео без явных слов в названии всё равно надо проверить глазами.
- Проверено на синтетическом видео: 26 кадров → 6 чёрных отброшено, 10 почти-дублей отброшено, видео-модом пропущено.

## Шаг 1e. YouTube: `collect_youtube.py`

- Решение 14.12: берём и трейлеры Steam, и YouTube. YouTube это отдельный `source=youtube`, его можно выключить, просто не запуская скрипт.
- **Риск:** ToS YouTube запрещает скачивание. В отчёте и README это надо назвать прямо, вместе с каналом каждого видео (оно пишется в `title`).
- Список видео `configs/youtube_videos.csv` (`class,youtube_url`) заполняется руками. Нужен геймплей без фейскама и оверлеев, для Skyrim и Oblivion ванильная игра.
- Сначала скачиваются только метаданные. Фильтр модов проверяет название, описание и теги, и только потом скачивается видео (до 1080p, без звука).

## Шаг 1d. Пресс-киты: `presskit_helpers.py`

Универсального API нет: у одних публичная страница, у других ZIP, у третьих регистрация для прессы (такие не берём, условия запрещают). `page` вытаскивает ссылки на картинки со страницы (дальше ручная чистка от логотипов и артов), `folder` делает манифест из распакованного архива.

## Шаг 2. `download_images.py`

- Сохраняет файл под именем `sha256[:16].jpg` → одинаковые байты = одно имя.
- `img.verify()` отсекает битые файлы.
- Принимает любой CSV с колонками `class,url,source,source_id`, поэтому вики/пресс-киты можно добавить тем же скриптом.
- Заголовок `Accept: image/*` обязателен для Fandom CDN, иначе 403. Расширение файла берётся из реального формата (Fandom отдаёт webp).

## Шаг 3. `dedup_and_split.py`

1. **SHA-256** ловит только побайтовые копии.
2. **pHash** (64 бита, DCT 8×8 низких частот) ловит ресайз, пересжатие, лёгкий цветовой сдвиг, другой язык UI на той же сцене. Расстояние = число различающихся бит (Хэмминг).
3. **Против теста:** train-картинка в пределах `THRESH_TEST=10` от любой тестовой → удаляется. Важно: фото экрана и чистый скриншот обычно дают *большое* расстояние даже для одной сцены, так что это защита от очевидных случаев (например, сфотографировала скриншот из Steam), а не гарантия. Об этом стоит сказать на защите честно.
4. **Кластеры:** union-find склеивает цепочки A~B~C. Кластер целиком идёт в одну выборку → «почти-дубликаты держать в одной выборке».
5. **Split** (`configs/split.json`, вариант C, выбран 16.12): для каждого класса заданы `val_sources` (целые источники), `val_source_ids` (целые трейлеры Steam), `val_groups` (15-минутные куски YouTube) и `gap_groups` (соседние с ними куски: не идут ни в train, ни в val, `split=gap`). Кластер, где есть val-строка, уходит в val целиком; иначе кластер с gap-строкой — в gap; остальное в train. Все id вписаны в конфиг буквально. Если у класса нет правил, работает запасной режим: случайно по кластерам, 20% в val.
6. `near_pairs.csv` — все пары с расстоянием ≤ 14, отсортированы. Открой 20–30 пар на границе 6–12 и выбери порог глазами. Это и есть обоснование порога для отчёта.

Проверено на синтетике: точный дубль удалён, картинка рядом с тестом удалена (dist=10), ни один кластер не разрезан между train и val.

## Что вышло из Steam (проверено 14.12, 7 языков)

| class | Steam app | уникальных скриншотов |
|---|---|---|
| persona5_royal | 1687950 | 16 |
| persona3_reload | 2161700 | 32 |
| metaphor_refantazio | 2679460 | 40 |
| genshin_impact | — | **нет в Steam** |
| honkai_star_rail | — | **нет в Steam** |
| baldurs_gate_3 | 1086940 | 19 |
| pathfinder_wotr | 1184370 (Enhanced) | 12 (+3 трейлера, Fandom нет) |
| skyrim | 489830 + 72850 | 8 + 14 |
| oblivion | 22330 (GOTY) | 29 (Remastered 2623190: 6) |
| phantom_blade_zero | 4115450 | 9 (+4 трейлера, Fandom ~144) |
| onimusha_wots | 2638890 | 10 (+9 трейлеров, Fandom ~265) |

Цифры до pHash-дедупа: часть языковых версий схлопнется в кластеры.

## Дополнительные данные после заморозки split (19.12.2026, `data/extra_manifest.csv`, только train)
- `bg3_own_maps`: 12 собственных скриншотов экрана карты Baldur's Gate 3 (2559×1439, PNG). Скриншот того же экрана карты, что на dev-фото («Цирк Конца Дней»), отложен и не добавлен.
- `bg3_wiki_maps`: 7 изображений карт с bg3.wiki, категория Location_map_images. Ссылки на страницы файлов: `C:\dssc\data\new_images\bg3_wiki_maps\sources.csv`.
  Credit: map images from bg3.wiki (https://bg3.wiki), licensed CC BY-NC-SA 4.0; game content © Larian Studios.
- Все 19 картинок прошли проверку на дубли: ни одного совпадения sha256 со split, pHash до любой картинки web val/gap и dev-фото не меньше 14 бит (порог 8).
## ДОГАДКИ (помечены и в коде)

- `THRESH=8`, `THRESH_TEST=10` — типичные значения для 64-битного pHash, не подобраны. Подобрать по `near_pairs.csv`.
- Skyrim: SE + оригинал вместе (без модов подтверждено, какое издание — нет).
- Oblivion: оригинал 2009 — подтверждено 14.12.
- 15.12 класс divinity_os2 заменён на pathfinder_wotr (Enhanced Edition, есть под Mac). Fandom-вики по WotR почти пустая (5 широких картинок, немецкие плитки навигации), поэтому для этого класса вики нет: нужны пресс-кит и/или YouTube. Вики Pathfinder: Kingmaker не брать, это другая игра.
- 14.12 классы hollow_knight и castlevania_dominus заменены на phantom_blade_zero и onimusha_wots (Onimusha: Way of the Sword 2026, не старые Warlords и Onimusha 2).
- Вики Phantom Blade и Onimusha покрывают всю серию, поэтому берутся только статьи из категорий именно PBZ и Way of the Sword (`mode: page_images`). Там много кадров из катсцен, пролистай глазами.

## Контрольные вопросы

3. Почему кадры одного трейлера нельзя делить между train и val, даже если pHash у них разный?
4. Почему val из другого источника (трейлеры), а не случайные 20%? Что это меняет в val-метрике и в подборе температуры?

## Контрольные вопросы (первая версия) (может спросить преподаватель)

1. Почему SHA-256 недостаточно для дедупликации и что именно ловит pHash, а что нет?
2. Почему split по кластерам, а не по отдельным картинкам? Что случится с val-метрикой, если японская и английская версия одного скриншота окажутся в train и val?
