# Конвейер ИИ-сериала

[English version](README.md) · [Как это устроено](PLAN_RU.md)

Автор: [Qudrat-758](https://github.com/Qudrat-758)

Превращает текстовую раскадровку в анимированный комикс: рисованные кадры с движением камеры, голоса с эмоциями, музыка,
звуки, подписи, титры и субтитры. Тяжёлые модели работают на **бесплатных видеокартах вашего собственного аккаунта Kaggle**,
всё остальное делает обычный компьютер без видеокарты.

```
раскадровка (txt) ──► картинки   FLUX.2 klein            ┐ Kaggle, бесплатная видеокарта
                  ──► голоса     Qwen3-TTS, Fish Audio   ┘
                  ──► движение камеры, звук, титры, субтитры   ваш компьютер ──► mp4 + srt
```

Репозиторий пустой: вы наполняете его своим - героями, голосами, раскадровкой, своим аккаунтом Kaggle.

| Что ваше | Куда |
|---|---|
| ключ Kaggle | файл `.env` (образец - `.env.example`) |
| герои, места, голоса, звуки, титры | `projects/my-series/project.json` |
| раскадровка | `projects/my-series/script/` |
| фото и рисунки героев (необязательно) | `input/cast/` |
| записи голосов (необязательно) | `input/voices/` |
| музыка, звуки (необязательно) | `input/music/`, `input/sounds/` |
| готовое видео появится здесь | `output/my-series/` |

В каждой из этих папок лежит README: что туда класть и как записать. Отдельно, в папке `examples/`, есть **пример**:
короткая сцена с двумя выдуманными героями, на русском (`demo-ru`) и на английском (`demo`).

**Состояние.** Задания в `kaggle/jobs` - очищенная копия заданий, которыми делались полные серии по 35-40 минут. После
очистки русское демо сделано на Kaggle от начала до конца (декабрь 2026, Windows 11). Английское использует те же задания
и картинки, но его голоса там не записывались. Kaggle иногда меняется, поэтому начните с проверочного задания и демо.

## Что нужно

- Windows, macOS или Linux, 8 ГБ памяти, около 5 ГБ места на диске. Проверено на Windows 11.
- Python 3.11 или новее, git, ffmpeg.
- Свой бесплатный аккаунт [Kaggle](https://www.kaggle.com) с **подтверждённым телефоном**: без этого Kaggle не даёт
  заданиям ни видеокарту, ни интернет. Бесплатно обычно дают 30 часов видеокарты в неделю.

## Установка с нуля

**1. Программы.** Windows: нажмите «Пуск», напишите PowerShell, откройте и выполните по одной строке:

```powershell
winget install Python.Python.3.12
winget install Git.Git
winget install Gyan.FFmpeg
```

macOS: `brew install python git ffmpeg`. Debian/Ubuntu: `sudo apt install python3-venv git ffmpeg`.
Закройте окно, откройте новое и проверьте: `python --version`, `ffmpeg -version`.

**2. Этот репозиторий.**

```powershell
git clone <адрес этого репозитория>
cd ai-series-pipeline
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

На macOS/Linux четвёртая строка другая: `source .venv/bin/activate`. В каждом новом окне сначала снова зайдите в папку
и выполните строку с `activate`. Если Windows пишет, что запуск сценариев запрещён, выполните
`Set-ExecutionPolicy -Scope Process RemoteSigned` и повторите: это действует только до закрытия окна.

**3. Первое видео, аккаунт ещё не нужен.**

```powershell
python tools/render.py demo-ru
```

Через минуту-две появится `output/demo-ru/demo-ru.mp4`. Это черновик: вместо картинок серые карточки, вместо голосов
писк, но ритм, подписи, музыка и титры уже настоящие. Если видео открывается, часть на компьютере работает.

**4. Ваш ключ Kaggle.** На kaggle.com откройте *Settings* (настройки), подтвердите телефон (*Phone verification*), затем
в разделе *API* создайте токен. Скопируйте файл `.env.example` под именем `.env` и вставьте токен после
`KAGGLE_API_TOKEN=`. Подходит и ключ старого вида: имя и ключ. Файл `.env` в git не попадает. Никому не показывайте ключ
и не пишите его в код.

```powershell
copy .env.example .env
notepad .env
python tools/kjob.py quota
python tools/kjob.py run smoke --project demo-ru --max-hours 0.2
```

`quota` показывает, сколько часов видеокарты осталось, `smoke` проверяет видеокарту и интернет на Kaggle.

## Демо с настоящими картинками и голосами

Всё вместе заняло 0,43 часа видеокарты, плюс ожидание в очереди Kaggle. Каждая переделка - ещё около 0,1 часа: почти
всё это время уходит на загрузку моделей.

**Картинки.** Сначала карточки героев. Это портреты-образцы, по ним герой остаётся одинаковым во всех кадрах.

```powershell
python tools/images.py cards demo-ru
python tools/kjob.py dataset demo-ru-img-in
python tools/kjob.py run img_klein --project demo-ru --max-hours 1
python tools/images.py import demo-ru
python tools/images.py sheet demo-ru
```

Откройте `output/demo-ru/img/sheets/cards_00.jpg`, выберите вариант каждого героя и рисуйте кадры:

```powershell
python tools/images.py pick demo-ru nora=1 bolt=2
python tools/images.py frames demo-ru
python tools/kjob.py dataset demo-ru-img-in
python tools/kjob.py run img_klein --project demo-ru --max-hours 1
python tools/images.py import demo-ru
```

Кадр не удался? `python tools/images.py redo demo-ru 0106 --seeds 2,3,4`, потом снова `dataset`, `run`, `import` и
`python tools/images.py pick demo-ru 0106=3`.

**Голоса.** Сначала придуманные голоса по описанию. Послушайте `output/demo-ru/voice/design/*.wav` и выберите:

```powershell
python tools/voices.py design demo-ru
python tools/kjob.py dataset demo-ru-design-in
python tools/kjob.py run voice_design --project demo-ru --max-hours 0.5
python tools/voices.py import demo-ru
python tools/voices.py pick demo-ru nora=1 bolt=2
```

Потом все реплики. Каждая записывается дважды, Whisper проверяет слова, лучший дубль выбирается сам. Строка с `ruaccent`
добавляет правильные ударения:

```powershell
pip install ruaccent
python tools/voices.py lines demo-ru
python tools/kjob.py dataset demo-ru-voice-in
python tools/kjob.py run voice_fish --project demo-ru --max-hours 1
python tools/voices.py import demo-ru
python tools/voices.py final demo-ru
```

**Видео.**

```powershell
python tools/render.py demo-ru
```

Движение камеры станет объёмнее, если перед `render` выполнить `pip install -r requirements-depth.txt` и
`python tools/motion.py depth demo-ru`. Это необязательно.

Если задание стоит в очереди больше двух часов, программа выйдет и подскажет, как вернуться (`kjob.py wait ...`).
Не отменяйте задание на сайте: новое встанет в конец очереди.

## Свой сериал

Папка `projects/my-series` уже готова, она пустая. Заполните в ней две вещи.

**1. `project.json`**: язык, стиль картинок, места, герои (внешность, карточка, голос), звуки, титры. Что писать в каждом
поле - в [projects/my-series/README.md](projects/my-series/README.md).

**2. `script/s01.txt`**: раскадровка первой сцены. Файл создайте сами, заготовка для копирования - в
[projects/my-series/script/README.md](projects/my-series/script/README.md). Так выглядит кусочек из примера:

```
== S01 Последнее печенье | place: kitchen | time: night
SHOT 0105 2.5 cu | nora | Nora looks over her glasses, narrowed eyes | hold
  nora [quiet, dangerous] Болт.
  ~ 0.5
  nora [angry] ГДЕ МОЁ ПЕЧЕНЬЕ?!
```

- `SHOT` = номер, наименьшая длина в секундах, крупность | кто в кадре | что в кадре, по-английски | камера.
  - Крупность: `cu` крупно, `cu_low` крупно снизу, `medium` средний, `two` двое, `wide` общий, `low` снизу, `insert` деталь.
  - Камера: `hold` почти стоит, `push push_slow push_fast` наезд, `pull` отъезд, `pan_l pan_r` влево и вправо,
    `tilt_up tilt_down` вверх и вниз, `shake` тряска, `whip` рывок, `flash` вспышка, `flicker` мигание, `spin` поворот,
    `none` стоит.
- `[quiet, dangerous]` = как сказать, по-английски. Реплика КАПСОМ - крик, одно слово КАПСОМ - громче остальных.
- `~ 0.5` = пауза. `SFX`, `AMB`, `MUSIC` = звук, фон, музыка. Полное описание - в начале файла `tools/script.py`.

`python tools/script.py stats my-series` покажет длину, `python tools/render.py my-series` - ритм. Исправлять раскадровку
на этом шаге намного дешевле, чем после рисования кадров. Дальше те же команды, что в демо, только вместо `demo-ru` пишите
`my-series`.

Свой голос: положите чистую запись 10-15 секунд в `input/voices/` и укажите в `project.json` поля `ref_wav` (файл) и
`ref_text` (точные слова записи). Своя картинка героя: положите в `input/cast/` и укажите в `card_image`.

## Люди, голоса и честность

- Лицо и голос реального человека - только если он ясно согласился. За ребёнка решают родители.
- Говорите зрителям, что видео сделано с помощью ИИ.
- Датасеты и задания создаются закрытыми. Но ваши материалы всё равно уходят на Kaggle: не загружайте то, что не должно
  покидать дом.
- Перед публикацией своей копии: `python tools/check_secrets.py`.

## Модели и лицензии

Код - под лицензией [MIT](LICENSE). Моделей в репозитории нет, их скачивают задания, и у каждой своя лицензия.
Перед использованием проверьте действующий текст сами:

| Для чего | Модель | Лицензия |
|---|---|---|
| картинки | FLUX.2 klein 4B | Apache 2.0 |
| придуманные голоса | Qwen3-TTS 1.7B VoiceDesign | Apache 2.0 |
| реплики | Fish Audio S2 Pro (веса) | Fish Audio Research License: **только исследования и некоммерческое использование**; нужна надпись "Built with Fish Audio" |
| реплики | fish-speech (код) | Fish Audio Community License |
| проверка слов | Whisper large-v3-turbo | MIT |
| глубина (необязательно) | Depth Anything V2 Small | Apache 2.0 |
| ударения (необязательно) | RUAccent | MIT |

Значит, видео с голосами Fish Audio S2 Pro нельзя продавать и монетизировать без отдельной лицензии Fish Audio.

## Частые проблемы

| Сообщение | Что делать |
|---|---|
| `the storyboard is empty` | положите файл `s01.txt` в `projects/my-series/script/` |
| `fill in ...` | заполните названное поле в `project.json` |
| `Kaggle does not see your account` | проверьте `.env`: имя файла ровно такое, без `.txt` на конце |
| `no GPU quota in the answer` | подтвердите телефон на Kaggle |
| `dataset ... is not ready` | сначала выполните `kjob.py dataset ...` и дождитесь «dataset is ready» |
| `both GPU slots are busy` | Kaggle ведёт два задания с видеокартой сразу: подождите или добавьте `--wait-slot 5` |
| задание закончилось с ошибкой | откройте `kaggle/results/<проект>-<задание>/v<N>/result.json` и папку `logs` рядом |
| квадратики вместо букв | укажите в `.env` в строке `FONT_FILE` шрифт с вашим алфавитом |
