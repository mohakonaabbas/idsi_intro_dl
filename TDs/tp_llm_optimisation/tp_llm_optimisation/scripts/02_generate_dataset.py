"""Génère le dataset fil rouge (350 tickets IT -> JSON) et les 4 prompts de benchmark."""
import json
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import config

SCENARIOS = [
    {
        "categorie": "reseau",
        "service": "VPN",
        "action": "diagnostic_client",
        "templates": [
            "Mon VPN coupe toutes les {n} minutes depuis {event}, impossible d'accéder au serveur {target}.",
            "Erreur de connexion VPN ({code}) en télétravail, je suis bloqué pour pousser sur {target}.",
            "Le tunnel VPN reste bloqué sur 'Authentification en cours' depuis {event}.",
        ],
    },
    {
        "categorie": "reseau",
        "service": "WiFi",
        "action": "verification_borne",
        "templates": [
            "Plus aucun accès WiFi dans la salle {room} depuis {event}, les PC ne reçoivent pas d'IP.",
            "Débit WiFi extrêmement lent au {room}, les visioconférences coupent sans arrêt.",
            "Impossible de se connecter au SSID interne dans le bâtiment {room}.",
        ],
    },
    {
        "categorie": "acces",
        "service": "ActiveDirectory",
        "action": "reinitialisation_mdp",
        "templates": [
            "Mon compte Windows est verrouillé après {n} tentatives, je ne peux plus ouvrir ma session.",
            "Mot de passe expiré ce matin, impossible de me connecter à {target} ni à ma messagerie.",
            "Erreur d'authentification AD ({code}) sur mon poste depuis {event}.",
        ],
    },
    {
        "categorie": "acces",
        "service": "GitLab",
        "action": "attribution_droits",
        "templates": [
            "Je n'ai pas les droits de push sur le dépôt {target}, pouvez-vous m'ajouter comme Maintainer ?",
            "Accès refusé (403) sur le projet {target} alors que je viens de rejoindre l'équipe.",
            "Ma clé SSH est rejetée par le serveur {target} depuis {event}.",
        ],
    },
    {
        "categorie": "materiel",
        "service": "PosteTravail",
        "action": "remplacement_materiel",
        "templates": [
            "La batterie de mon laptop ne charge plus au-delà de {n}%, l'ordinateur s'éteint dès que je débranche.",
            "Mon écran externe clignote puis devient noir toutes les {n} minutes dans le bureau {room}.",
            "Le ventilateur fait un bruit anormal et le PC surchauffe dès que je lance {target}.",
        ],
    },
    {
        "categorie": "logiciel",
        "service": "Messagerie",
        "action": "reconfiguration_client",
        "templates": [
            "Outlook ne synchronise plus mes emails reçus depuis {event}, code erreur {code}.",
            "Impossible d'envoyer des pièces jointes sur la messagerie interne depuis {event}.",
            "Mon calendrier partagé ne s'affiche plus dans le client mail.",
        ],
    },
    {
        "categorie": "securite",
        "service": "Antivirus",
        "action": "analyse_quarantaine",
        "templates": [
            "Alerte antivirus répétée ({code}) lors de l'ouverture d'un fichier reçu par mail.",
            "Un script interne utilisé pour {target} a été mis en quarantaine par l'EDR ce matin.",
            "Fenêtre suspecte demandant mes identifiants {target} apparue après {event}.",
        ],
    },
]

PRIORITIES = [
    ("critique", ["Urgent : ", "BLOQUANT : ", "Production arrêtée : "]),
    ("haute", ["Prioritaire : ", "Merci de traiter rapidement : ", ""]),
    ("moyenne", ["Bonjour, ", "Quand vous avez un moment : ", ""]),
    ("basse", ["Non urgent : ", "Pour information : ", "À planifier : "]),
]

EVENTS = ["la mise à jour Windows", "ce matin", "hier soir", "le redémarrage du serveur", "mon retour de congés"]
TARGETS = ["GitLab", "Jenkins", "le cluster GPU", "l'ERP", "la base PostgreSQL", "SharePoint"]
ROOMS = ["B204", "A102", "C305", "OpenSpace Nord", "Salle Turing"]
CODES = ["ERR_401", "TIMEOUT_504", "AUTH_FAIL", "DNS_002", "SYNC_89"]


def generate_tickets(n_total: int = 350, seed: int = 42):
    rng = random.Random(seed)
    rows = []
    for idx in range(n_total):
        sc = rng.choice(SCENARIOS)
        prio, prefixes = rng.choice(PRIORITIES)
        tpl = rng.choice(sc["templates"])
        text = rng.choice(prefixes) + tpl.format(
            n=rng.choice([3, 5, 10, 15, 20]),
            event=rng.choice(EVENTS),
            target=rng.choice(TARGETS),
            room=rng.choice(ROOMS),
            code=rng.choice(CODES),
        )
        target_json = {
            "categorie": sc["categorie"],
            "priorite": prio,
            "service": sc["service"],
            "action": sc["action"],
        }
        rows.append({
            "id": idx,
            "split": "train" if idx < 300 else "val",
            "ticket": text,
            "target": target_json,
        })
    return rows


PROMPTS_BENCH = [
    {
        "id": "struct_json",
        "type": "structure",
        "prompt": (
            "Système: Extrais les informations du ticket en JSON strict "
            "(categorie, priorite, service, action).\n"
            "Ticket: Urgent : Mon VPN coupe toutes les 10 minutes depuis la mise à jour Windows, "
            "impossible d'accéder au serveur GitLab.\nJSON:"
        ),
    },
    {
        "id": "struct_code",
        "type": "structure",
        "prompt": (
            "Écris une fonction Python propre et typée qui implémente une recherche dichotomique "
            "(binary_search) dans une liste triée d'entiers :\n```python\n"
        ),
    },
    {
        "id": "free_explain",
        "type": "libre",
        "prompt": (
            "Explique de manière intuitive à un étudiant en informatique pourquoi la bande passante "
            "mémoire est le principal goulot d'étranglement lors de la génération de texte par un LLM."
        ),
    },
    {
        "id": "free_story",
        "type": "libre",
        "prompt": (
            "Rédige un court paragraphe de science-fiction racontant la première conversation entre "
            "un robot logisticien autonome et un ingénieur un soir d'hiver."
        ),
    },
]


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = generate_tickets(n_total=350, seed=42)
    with open(config.TICKETS_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(config.PROMPTS_BENCH_PATH, "w", encoding="utf-8") as f:
        json.dump(PROMPTS_BENCH, f, ensure_ascii=False, indent=2)

    print(f"Dataset généré : {config.TICKETS_PATH} ({len(rows)} exemples : 300 train / 50 val)")
    print(f"Prompts générés : {config.PROMPTS_BENCH_PATH} ({len(PROMPTS_BENCH)} prompts)")


if __name__ == "__main__":
    main()
