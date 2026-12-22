# Раскадровка · Storyboard

**RU.** Положите сюда текстовые файлы: одна сцена - один файл, `s01.txt`, `s02.txt` и так далее. Начать можно с этого:

**EN.** Put text files here: one scene - one file, `s01.txt`, `s02.txt` and so on. You can start with this:

```
== S01 Название сцены | place: a small room | time: morning

SHOT 0101 3.0 title | - | TITLE: Серия 1 / Название | title

SHOT 0102 3.0 wide | hero1 | What is in the picture, in English | push_slow
  hero1 [calm] Первая реплика.
  ~ 0.5
  hero1 [surprised] Вторая реплика?

SHOT 0103 2.0 insert | - | A detail, in English | push
```

`hero1` - имя героя из `project.json`. Проверка · Check:

```
python tools/script.py stats my-series
python tools/render.py my-series
```

Все правила записи · All the rules: `tools/script.py`. Образец · Sample: `examples/demo-ru/script/s01.txt`,
`examples/demo/script/s01.txt`.
