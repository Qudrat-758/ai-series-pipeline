# Ваш сериал · Your series

**RU.** Это пустой проект. Заполните `project.json`, положите раскадровку в папку `script/`, свои фото, голоса и музыку -
в папку `input/` в корне. Заполненный образец: `examples/demo-ru`. Для второго сериала скопируйте эту папку под другим
именем (латинские буквы, цифры, дефис) и пишите это имя в командах вместо `my-series`.

**EN.** This is an empty project. Fill in `project.json`, put the storyboard into `script/`, and your own photos, voices and
music into `input/` in the root folder. A filled-in sample: `examples/demo`. For a second series copy this folder under
another name (latin letters, digits, hyphen) and use that name in the commands instead of `my-series`.

## project.json

| Поле · Field | Что писать | What to write |
|---|---|---|
| `title` | название | title |
| `language` | язык реплик: `ru`, `en`, `de` ... | language of the lines |
| `style` | стиль картинок, по-английски; пусто = стиль демо | picture style, in English; empty = the style of the demo |
| `locations` | места: `"kitchen": "a small round kitchen, ..."` | places |
| `times` | время суток: `"night": "stormy night"` | times of day |
| `characters` | герои; `hero1` замените своим именем латиницей, маленькими буквами | characters; replace `hero1` with your own short lowercase name |
| `names` | как героя зовут в описаниях кадров: `["Nora"]` | how the character is called in the descriptions of the shots |
| `desc` | внешность одной строкой, по-английски | appearance in one line, in English |
| `card` | описание портрета-образца, по-английски | description of the reference portrait, in English |
| `card_image` | или своя картинка: `input/cast/hero1.png` | or your own picture |
| `voice.design`, `voice.sample` | описание придуманного голоса, по-английски, и что он скажет в пробе (10-15 секунд речи) | description of an invented voice, in English, and what it says in the sample (10-15 s of speech) |
| `voice.ref_wav`, `voice.ref_text` | или своя запись: `input/voices/hero1.wav`, и её точные слова | or your own recording and its exact words |
| `voice.effect` | `none`, `robot`, `deep`, `giant`, `ghost`, `small` ... - список в `tools/voices.py` | the list is in `tools/voices.py` |
| `sound.sfx` | звуки: `"door": ["input/sounds/door.wav", -8]` (файл, громкость в дБ) | sounds: file, volume in dB |
| `sound.amb` | фон: `"rain": ["input/sounds/rain.wav", -26]` | ambience |
| `sound.music` | музыка: `"theme": ["input/music/theme.mp3", -20, {"loop": true, "duck": 8}]` | music |
| `credits` | титры: `["big", "Название"]`, `["head", "Герои"]`, `["row", "Нора"]`, `["gap", ""]` | credits |

Вместо файла можно взять готовый звук по формуле, например `"synth:storm"`: список в `tools/sfx_synth.py`.
Instead of a file you can use a sound made by a formula, such as `"synth:storm"`: the list is in `tools/sfx_synth.py`.
