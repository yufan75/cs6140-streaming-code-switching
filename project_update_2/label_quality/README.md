# Label quality: human spot check of LLM language labels (Final)

Owner: Yufan. Data: data-v1.1, mBERT `labeled_tokens.jsonl` (word-level LID labels are shared by mBERT and XLM-R).

**No original text is stored in this folder.** The filled-in word table
(`spot_check_words.csv`) contains SwitchLingua text and stays on the annotator's machine,
outside the repo (dataset license). `spot_check_sample.py` refuses to write inside a git repo.

## Files

| File | Content |
|---|---|
| `spot_check_sample.py` | Draws the sample and writes the word table (local only). |
| `spot_check_summary.py` | Counts the filled-in table; writes the summary below. |
| `sampled_sequence_ids.txt` | The 80 sampled sequence ids (ids only). |
| `spot_check_summary.md` / `.json` | Results: counts, label names and sequence ids only. |

## Sample

- The 8 pairs whose labels come from an LLM: es, vi, ms, hi, fr, de, it, philippines (each with en).
  The 6 `script_rule` pairs (ar, zh, ja, yue, ko, ru) are not checked.
- 10 random sequences per pair, seed `6140:<pair>`; 80 sequences, 1,446 words.
- 3 of the 80 sequences were in the earlier (model-assisted) pilot review; they are kept.
- Unit of checking: whitespace words. Punctuation, numbers and symbols are skipped. A word whose
  subwords carry different labels is marked `MIXED`.

## Checking rules

Each word answers one question: is the label right for English vs. the pair's other language?
The rules are applied in this order.

1. **Names first.** The labelling prompt (report, "LLM-based LID for Latin-script Text") judges
   names by their written form: English form → `en`, native form → the other language, the same in
   both or from a third language → `UNKNOWN`. A name labelled this way is **not counted as wrong**.
   The check records what a stricter rule, *every name is language-neutral*, would change:
   - `name`: a name that does not change the switch labels;
   - `name-switch`: a name labelled as a language at the start or end of a sentence, adding
     **one** false switch;
   - `name-switch-2`: a name labelled as a language with the other language on both sides,
     adding **two** false switches.
   The note goes on the last word of the name that is labelled as a language.
2. **Loanwords: spelling decides.** English spelling → `en` (`prof`, `shopping`); spelling adapted
   to the other language → that language (`week-end` in French, `Strategie` in German,
   `polis` in Malay). A label that disagrees with this rule is noted `loanword`, not counted as wrong.
3. **Same spelling in both languages** (`Die`, `hat`, `Video`, `come`, `point`, `main`): the
   neighbouring words decide.
4. **Acronyms** (`acronym`), **compounds that mix the two languages** (`compound`), **affixes on an
   English root** (`affix`) and **particles attached to an English word** (`particle`) are noted,
   not counted as wrong.
5. `wrong = 1` only when the label is clearly wrong under the rules above.

## Results (see `spot_check_summary.md`)

- **Word labels are accurate:** 1 wrong label in 1,446 words (0.07%, 95% Wilson CI 0.01–0.39%):
  a common German compound labelled `UNKNOWN`.
- **The name rule creates switches:** names mostly follow the prompt's rule, so English-form names,
  and English words inside names (`Galaxy`, `South`), are labelled `en`, and other names `UNKNOWN`;
  one name can therefore be split (an English first name `en`, a foreign surname `UNKNOWN`). Inside a
  non-English sentence such a name adds a switch the speaker did not make: 18 of 171 word-level
  switches in the sample (10.5%), clustered in vi–en (8 of 26) and hi–en (6 of 41). A rule that
  treats every name as neutral would remove them. This is a rule choice, not a labelling error; the
  only exceptions seen are a few inconsistent cases (the same team name `en` in one sentence and
  `UNKNOWN` in another).
- **The hard pairs are not explained by this:** philippines–en has 0 and ms–en 1 false switch.
- Short single-word insertions of common English words are labelled, as intended by the relabelling.

## Limitations

- Small sample (10 sequences per pair) and a single annotator, so no inter-annotator agreement.
- The annotator judged English vs. non-English only, not the non-English language in detail.
- The stricter name rule and the acronym notes were fixed during this check, not during labelling;
  the loanword rule matches the prompt ("English words kept in English form → e").
- "Switches in sample" counts label changes between consecutive words (`UNKNOWN` skipped); it
  approximates, but is not identical to, the subword switch labels.

## Reproduce

```bash
python3 spot_check_sample.py      # writes the local word table (default: local_tools/spot_check/)
# fill in the columns `wrong`, `correct_label`, `note` by hand
python3 spot_check_summary.py     # writes spot_check_summary.md / .json
```
