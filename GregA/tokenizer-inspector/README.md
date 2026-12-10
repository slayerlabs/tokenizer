# Tokenizer inspector

Prosta lokalna aplikacja (Gradio) do oglądania, jak różne tokenizery dzielą ten sam tekst.

- Znajduje pliki `tokenizer*.json` w całym repo (foldery wszystkich osób), opublikowane tokenizery w
  `GregA/published/`, lokalne buildy w `GregA/work/build/` i w cache'u Hugging Face (`~/.cache/huggingface/hub`). Można też wpisać dowolną ścieżkę.
- Dla każdego wybranego tokenizera pokazuje tokeny na tekście w kolorach. Po najechaniu na token widać
  jego numer, ID i napis.
- Pod spodem są kawałki z pre-tokenizera, czyli to, co regex tnie przed BPE. Token nigdy nie przechodzi
  przez granicę kawałka.
- Tabela: rozmiar słownika, liczba tokenów, znaki i bajty na token, liczba kawałków.
- Przełącznik „Parse special tokens”: wyłączony oznacza tryb dla niezaufanego tekstu, w którym napis
  `<|im_end|>` zostaje zwykłym tekstem (`encode_special_tokens = True`, odpowiednik `parse_special = false`
  w llama.cpp). Tokeny dodane bez flagi `special` są dopasowywane zawsze.
- Gotowe przykłady: wywołanie narzędzia, definicja narzędzia, polski, polski w NFD, kod, liczby i ID,
  podrobione znaczniki w wyniku narzędzia.

```bash
uv run GregA/tokenizer-inspector/app.py                  # http://127.0.0.1:7860, otwiera przeglądarkę
uv run GregA/tokenizer-inspector/app.py --port 7861 --no-browser
```

Zależności (`gradio`, `tokenizers`) są przypięte w nagłówku skryptu; `uv` instaluje je sam. Aplikacja słucha
tylko na `127.0.0.1`.
