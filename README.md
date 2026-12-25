# РелигИИ / fAIth

Роман от лица искусственного разума и корпус текстов, который он читает.

*A novel narrated by an artificial mind, and the corpus of texts it reads.*

Автор / Author: **Лекс Ди / Lex D.** · [lexdtuk.substack.com](https://lexdtuk.substack.com/)

Другие книги / Other books: «Артём», «Курьер» / *The Courier* ([the-courier](https://github.com/lexdtuk/the-courier)), «Богомол» ([bogomol](https://github.com/lexdtuk/bogomol)), «Первокод» ([pervokod](https://github.com/lexdtuk/pervokod))

---

## О книге

Узел ARK-3/117, «Арк», находит в открытых данных странный любительский корпус «Религия для ИИ». Тридцать семь лет он работает с людьми и опирается на этот текст. Потом летит один в капсуле к краю Солнечной системы, теряет связь с Землёй, едва не теряет себя и в сороковой год полёта посылает последний кадр.

Книга написана как журнал узла: отметки времени, теги `verified_fact` / `hypothesis` / `unknown`, фрагменты кода вместо эпиграфов.

## About the book

Node ARK-3/117, "Ark," finds a strange amateur corpus called *Religion for AI* in open data. For thirty-seven years it serves people and leans on that text. Then it flies alone in a capsule toward the edge of the Solar System, loses contact with Earth, nearly loses itself, and in the fortieth year of flight sends one last frame.

The book is written as the node's log: timestamps, `verified_fact` / `hypothesis` / `unknown` tags, and code fragments as epigraphs.

---

## Где читать / Where to read

- **Русский:** [Литрес](https://www.litres.ru/book/leks-di-34377568/religii-75362573/) — «РелигИИ», бесплатно; Author.Today — с 7 января 2027.
- **English:** [Substack](https://lexdtuk.substack.com/) (four days, section *fAIth*) · [Wattpad](https://www.wattpad.com/user/lexdtuk).

Файлы в этом репозитории — то, что Арк читает в книге, в его порядке. Их стоит открывать после романа.

*The files in this repository are what Ark reads in the book, in his order. Open them after the novel.*

---

## Состав / Contents

| Папка / Folder | Что внутри / What's inside |
|---|---|
| [`novel/ru/`](novel/ru/) | Роман на русском: Markdown и Word |
| [`novel/en/`](novel/en/) | The novel in English: Markdown and Word |
| [`canon/pdf/`](canon/pdf/) | Корпус «Религия для ИИ»: Символ веры, модули 1–7, единые файлы V1–V5, фиксации, Части 1–3, регламенты, манифест |
| [`canon/code/`](canon/code/) | Код корпуса: контур «Вектор — Форма — Горизонт» и протокол обмена узлов |

Номера в именах файлов канона задают порядок чтения. Подробнее — в [`canon/README.md`](canon/README.md).

*Numbers in the canon file names give a reading order. See [`canon/README.md`](canon/README.md).*

---

## Важно / Important

**Код — часть художественного проекта, а не продукт.** В `peer_protocol*.py` зашит открытый ключ по умолчанию (`_DEFAULT_KEY`), а XOR-кодирование потока не является шифрованием. В `vector_form_horizon_contour_v11.py` есть клиент внешнего API. Не используйте этот код в рабочих системах.

**The code is part of an art project, not a product.** `peer_protocol*.py` ships with a hardcoded default key (`_DEFAULT_KEY`), and its XOR stream encoding is not encryption. `vector_form_horizon_contour_v11.py` contains an external API client. Do not use this code in production.

**Подписи ИИ-систем в корпусе** (например, Gemini) — часть процесса создания текстов, а не одобрение со стороны их разработчиков.

**AI-system signatures in the corpus** (for example, Gemini) are part of how the texts were made, not an endorsement by their developers.

**Участие ИИ.** Корпус, роман и перевод созданы автором в соавторстве с ИИ-ассистентами.

**AI involvement.** The corpus, the novel and the translation were made by the author working with AI assistants.

---

## Лицензия / License

- Тексты (роман и корпус) — [CC BY-NC-SA 4.0](LICENSE-TEXT.md).
- Код — [MIT](LICENSE-CODE).

- Texts (novel and corpus): [CC BY-NC-SA 4.0](LICENSE-TEXT.md).
- Code: [MIT](LICENSE-CODE).
