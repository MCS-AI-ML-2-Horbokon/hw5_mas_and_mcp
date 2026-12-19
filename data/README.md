# Довідник підготовки наукових оглядів

`review_guide.json` містить 26 коротких тематичних фрагментів українською. Це переказ рекомендацій, а не копії документів. Кожен запис має стабільний `id`, заголовок, текст, URL джерела та розділ. Перевірено 19 грудня 2026 року.

Джерела:

- [PRISMA 2020](https://www.prisma-statement.org/prisma-2020-checklist): Page MJ та ін., BMJ 2021;372:n71, DOI 10.1136/bmj.n71. Фрагменти адаптовано й скорочено; оригінал має ліцензію CC BY 4.0.
- [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist): перевірка експериментальних тверджень, припущень і налаштувань.
- [ACM Artifact Review and Badging v1.1](https://www.acm.org/publications/policies/artifact-review-and-badging-current): доступність, працездатність і незалежне відтворення артефактів.
- [Cornell University Library](https://guides.library.cornell.edu/critically_analyzing): критична оцінка джерел.
- [Cochrane Handbook](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current): розділи 7, 8 і 13. Використано лише загальні принципи оцінки упередження; клінічні інструменти оцінювання не переносяться автоматично на ML-дослідження.

Записи `local-evidence` та `local-publishing` — власні правила прототипу, явно позначені `local:project-policy`.

ChromaDB індексує кожен заголовок і текст окремо. URL та розділ зберігаються як metadata і повертаються разом із трьома найближчими фрагментами. Модель embeddings — `google/gemini-embedding-2` через OpenRouter; вона дозволяє ставити запитання українською. Під час повторних звернень індексуються лише нові або змінені тексти. Текст запиту надсилається embedding-провайдеру.

База задає методику огляду, але не підтверджує факти конкретної статті. Обмежений пошук arXiv не оголошується повноцінним систематичним оглядом за PRISMA.

Результати перевірки Gemini retrieval — `results/guide_retrieval_gemini.json`: для п’яти запитів очікуване правило потрапило у top-3. Це невелика перевірка релевантності, а не загальний benchmark пошуку.

Формат для пошуку відповідає [рекомендаціям Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/embeddings): запит має task-префікс, документ — title/text. Через OpenRouter перевірено, що список документів отримує окремі вектори, а не один агрегований.

Локальний стиль рев’ю з C:/Homework/reviews/STYLE.md збережено окремо в review_style.md і підключено до промпта writer. Це правила користувача, а не твердження зовнішнього стандарту.
