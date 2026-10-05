# Документы заявки (Положение, п. 8)

| Требование | Файл |
|---|---|
| Резюме проекта RU + EN (≤ 1 стр.) и one-pager | `Qalqan_one-pager_RU.docx`, `Qalqan_one-pager_EN.docx` |
| Pitch-deck (10–12 слайдов), с заметками докладчика на 5–7 минут | `Qalqan_pitch-deck.pptx` |
| Техническое приложение (методика, данные, метрики, тест-кейсы, TRL) | `Qalqan_tech-appendix.docx` |
| Демо: видео до 5 минут | сценарий — `video_script.md`, приложение — `../../demo/` (в Colab — `../../colab/`) |
| Proposal для внутреннего отбора ОВПО (разделы по критериям п. 7), RU + EN | `Qalqan_proposal_RU.docx`, `Qalqan_proposal_EN.docx` |

Перед подачей осталось вписать **[ссылка на видео]** — слайд 9 и техприложение; откройте
репозиторий, если даёте на него ссылку. Подготовка к вопросам жюри — `qa_prep.md`.

Документы генерируются скриптами из `_build/` (Node.js: `npm install` в `_build`, затем
`node onepager.js <папка>`, `node proposal.js <папка>`, `node deck.js <файл.pptx>`,
`node appendix.js <файл.docx> <корень репозитория>`).
