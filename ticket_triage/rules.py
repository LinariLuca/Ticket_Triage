"""The baseline: what a rule-based (low-code style) workflow would do. Keywords written by hand, most matches wins."""

KEYWORDS = {
    "billing": ["fattura", "addebit", "rimborso", "pagamento", "pagato", "bonifico", "prezzo", "nota di credito"],
    "technical": ["errore", "applicazione", "aggiornamento", "lent", "sito", "schermo", "stampante", "sincronizz"],
    "account": ["password", "account", "profilo", "accesso", "verifica", "email"],
    "shipping": ["pacco", "corriere", "consegn", "spedizione", "tracking", "confezione", "ordin"],
    "cancellation": ["disdire", "annull", "recesso", "restitu", "rinnov", "interromp", "rispedire"],
}
UNKNOWN = "unknown"


def classify(text: str) -> str:
    """Category with most keyword hits; no hit or a tie for first place -> 'unknown' (a human has to look)."""
    text = text.lower()
    hits = sorted(((sum(k in text for k in words), cat) for cat, words in KEYWORDS.items()), reverse=True)
    return hits[0][1] if hits[0][0] > 0 and hits[0][0] > hits[1][0] else UNKNOWN
