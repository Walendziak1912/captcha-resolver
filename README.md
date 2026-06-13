## OwnRecaptcha - MVP (CLIP)

Ten projekt dostarcza prosty solver captcha obrazkowej w siatce, ktory:
- wykrywa obszar siatki na obrazie,
- rozpoznaje typ siatki (`3x3` lub `4x4`),
- ocenia kazdy kafelek modelem `CLIP` dla zadanego celu (np. `bus`, `hydrant`),
- zwraca indeksy kafelkow do zaznaczenia.

## Dlaczego CLIP na start

- Dziala bez trenowania od zera (zero-shot) i jest szybki do uruchomienia.
- Jeden pipeline obsluguje zarowno `3x3`, jak i `4x4`.
- Jest dobrym baseline przed przejsciem na model detekcyjny (np. YOLO).

## Uruchomienie

1. Instalacja zaleznosci:

```bash
pip install -e .
```

2. Przyklad uruchomienia:

```bash
python main.py --image examples/20260408101110.jpg --target bus --threshold 0.26
```

## Co dalej (rekomendacja)

- Jesli chcesz wysoka precyzje i stabilnosc na konkretnych klasach, najlepszym krokiem bedzie YOLO:
  - etykietowanie obiektow na obrazach,
  - trening detektora,
  - mapowanie bbox -> kafelki siatki.
- Najlepsza praktyka: zacznij od CLIP jako baseline, zbierz bledy, potem doloz YOLO dla klas problematycznych.
