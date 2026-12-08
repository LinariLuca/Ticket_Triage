"""
SYNTHETIC tickets in Italian. There is no real customer data here: every ticket is built from hand-written phrasings
plus realistic mess (greetings, typos, a second problem mentioned in passing). Each phrasing has an index, so we can
train on some phrasings and test on phrasings the model has never seen: the honest test.
"""

import random
from typing import Dict, List, Tuple

TEMPLATES: Dict[str, List[str]] = {
    "billing": [
        "Mi avete addebitato {amount} euro due volte sul mio conto",
        "La fattura numero {num} riporta un importo sbagliato",
        "Vorrei un rimborso per l'ordine {num}, il pagamento è stato doppio",
        "Non riesco a scaricare la fattura di {month}",
        "Il prezzo sulla fattura non coincide con quello dell'offerta",
        "Ho pagato ma risulta ancora da saldare l'abbonamento",
        "Quando mi arriva la nota di credito che mi avete promesso?",
        "Il bonifico di {amount} euro non è stato registrato",
    ],
    "technical": [
        "L'applicazione si chiude da sola appena la apro",
        "Ricevo l'errore {code} quando salvo il documento",
        "Il sito è lentissimo e non carica la pagina dei report",
        "Dopo l'ultimo aggiornamento il pulsante di esportazione non funziona",
        "Non si sincronizzano più i dati tra telefono e computer",
        "Lo schermo resta bianco quando provo ad aprire il file",
        "La stampante non viene più riconosciuta dal programma",
        "Continua a comparire un messaggio di errore {code} senza motivo",
    ],
    "account": [
        "Ho dimenticato la password e non ricevo l'email di recupero",
        "Non riesco più ad entrare nel mio profilo",
        "Vorrei cambiare l'indirizzo email associato al mio account",
        "Il mio account risulta bloccato dopo troppi tentativi",
        "Come faccio ad attivare la verifica in due passaggi?",
        "Vorrei eliminare il mio profilo e i miei dati",
        "Il codice di verifica che mi mandate non arriva mai",
        "Posso dare l'accesso a un collega del mio team?",
    ],
    "shipping": [
        "Il pacco {num} doveva arrivare una settimana fa",
        "Il corriere dice che ero assente ma ero in casa",
        "La confezione è arrivata danneggiata",
        "Posso cambiare l'indirizzo di consegna del mio ordine?",
        "Mi hanno consegnato un prodotto diverso da quello ordinato",
        "Il tracking è fermo da giorni al centro di smistamento",
        "Manca un articolo nella spedizione ricevuta",
        "Vorrei sapere quando consegnate l'ordine {num}",
    ],
    "cancellation": [
        "Vorrei disdire l'abbonamento a fine mese",
        "Voglio restituire il prodotto, non è quello che cercavo",
        "Come faccio ad annullare l'ordine {num}?",
        "Il recesso è possibile entro quanti giorni?",
        "Non voglio rinnovare il contratto in scadenza",
        "Devo rispedire il pacco al vostro magazzino, come funziona?",
        "Desidero interrompere il servizio immediatamente",
        "Mi sono pentito dell'acquisto, posso annullarlo?",
    ],
}
CATEGORIES = sorted(TEMPLATES)
GREETINGS = ["Buongiorno,", "Salve,", "Ciao,", "Gentile assistenza,", "", ""]
CLOSINGS = ["Grazie mille", "Attendo una risposta", "Cordiali saluti", "Grazie", "", ""]
MONTHS = ["gennaio", "marzo", "giugno", "settembre", "novembre"]
DISTRACTOR_PROBABILITY = 0.15  # a second, different problem is mentioned: the label stays the first one
TYPO_PROBABILITY = 0.08        # per word of 5+ letters


def add_typos(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    for i, word in enumerate(words):
        if len(word) >= 5 and rng.random() < TYPO_PROBABILITY:
            j = rng.randrange(1, len(word) - 2)
            words[i] = word[:j] + word[j + 1] + word[j] + word[j + 2:]  # swap two neighbouring letters
    return " ".join(words)


def fill(template: str, rng: random.Random) -> str:
    return template.format(amount=rng.choice([19, 49, 120, 299]), num=rng.randint(1000, 99999),
                           month=rng.choice(MONTHS), code=rng.choice(["404", "500", "E-17", "0x80"]))


def make_ticket(rng: random.Random, category: str, template_ids: List[int]) -> Tuple[str, str, int]:
    """Returns (text, label, template index used for the main problem)."""
    index = rng.choice(template_ids)
    parts = [fill(TEMPLATES[category][index], rng)]
    if rng.random() < DISTRACTOR_PROBABILITY:
        other = rng.choice([c for c in CATEGORIES if c != category])
        # Only phrasings of the same group: otherwise held-out phrasings would leak into training as 'wrong-label' text.
        parts.append(fill(TEMPLATES[other][rng.choice(template_ids)], rng))
    text = " ".join([rng.choice(GREETINGS), ". ".join(parts) + ".", rng.choice(CLOSINGS)]).strip()
    return add_typos(text, rng), category, index


def make_dataset(per_category: int, template_ids: List[int], seed: int) -> List[Tuple[str, str, int]]:
    rng = random.Random(seed)
    return [make_ticket(rng, c, template_ids) for c in CATEGORIES for _ in range(per_category)]
