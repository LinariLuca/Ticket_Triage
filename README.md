# 🎫 Ticket Triage: keyword rules vs machine learning

Customer-support tickets arrive in Italian and must go to the right team (billing, technical, account, shipping, cancellation). This project compares what a **rule-based workflow** (the kind you build in a low-code tool) and a **machine-learning model** can do, and when a ticket should go to a **human** instead.

> ⚠️ **The tickets are synthetic.** There is no real customer data: they are generated from hand-written phrasings, with greetings, typos and sometimes a second problem mentioned in passing. The numbers below say how the two approaches behave on this test, **not** how accurate they would be in a real company.

---

## 📊 Results (500 test tickets per test, seed 0)

| | Keyword rules | ML model |
|---|---|---|
| **Same phrasings as in training** (new tickets) | 78% | **95%** |
| **Phrasings never seen in training** | **81%** | 34% |

- With phrasings it has seen, the model beats the rules by a lot.
- With phrasings it has never seen, the model fails (34%; guessing would give 20%) while the rules hold. Rules carry human knowledge ("fattura" means billing), the model only knows what its examples contained.
- Training on more *different* phrasings per category helps only a little here (1 → 20%, 2 → 30%, 4 → 35%, 6 → 34%): 8 phrasings per category are too few to learn the language. A real system needs many real tickets, written by many people.
- **Safety net:** when the model is only routing tickets it is confident about (≥ 60%), the accuracy of those is 97% on familiar phrasings, but on unseen ones it is *not* more reliable (33%): its confidence cannot be trusted on text unlike what it saw.

**What I take from it:** a ML model is not automatically better than rules. The honest test is on text it has never seen, and the right first step in a company is usually rules for the obvious cases, ML (or an LLM) when there is enough varied real data, and a human for the rest.

**Caveat on the rules:** I wrote the keywords knowing the vocabulary of the generated tickets, so their 81% is optimistic.

---

## 🧠 How it works

- **Generator** (`generate.py`): phrasings written by hand, with names, amounts, typos (swapped letters) and a 15% chance of a second problem from another category. Phrasings 0-5 are for training, 6-7 only for the hard test (the generator makes sure the held-out ones do not leak into the training tickets, not even as a second problem).
- **Rules** (`rules.py`): count the keywords of each category; no match or a tie means "unknown".
- **Model** (`model.py`): TF-IDF on words and on groups of letters (letters survive typos) + logistic regression, with a confidence value.
- **Evaluation** (`evaluate.py`): the two tests above, the confidence check, the training-variety test and a confusion matrix (`docs/confusion_unseen.png`).

---

## 📂 Project Structure

- **ticket_triage/** – generator, rules, model, evaluation, command line
- **docs/** – `results.json` and the confusion matrix of the hard test
- **tests/** – 8 automated tests

---

## 💡 How to Run

```bash
git clone <this repository>
cd Ticket_Triage
python3 -m venv .venv && source .venv/bin/activate
pip install scikit-learn matplotlib

python -m ticket_triage evaluate                                  # all the numbers above (a few seconds)
python -m ticket_triage classify "Non riesco a scaricare la fattura di marzo"   # try your own ticket
python -m unittest discover -s tests -v
```

---

## ⚠️ Limits

- Synthetic data, only 8 phrasings per category, only Italian.
- One random seed. The size of the gaps (not only their sign) would change a little with other seeds.
- Not tried: pretrained language models or LLMs, which are the natural next step for text of this kind.

---

## 📬 Contact & Collaboration

For questions, suggestions, or collaborations on this or **other larger projects**, feel free to reach out:

📧 **luca.linari@gmail.com**
