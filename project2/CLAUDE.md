# CLAUDE.md — Projet 2 : agent d'alerte chute, 100 % local (15.071 Projet 2)

> Rendu : **mardi 8 décembre 2026**. Gel du code : **lundi 7 décembre, 20 h**.
> Langue de travail : français. Code, commentaires, README, slides, vidéo et voix du produit : **anglais**.
> Ce fichier complète le `CLAUDE.md` du Projet 1 à la racine (contexte, données, modèle de chute). En cas de contradiction, **ce fichier gagne** pour tout ce qui est sous `project2/`.
> Lance toujours Claude Code **depuis `project2/`** : il lit alors ce fichier et celui de la racine.

---

## 0. À LIRE EN PREMIER

### 0.0 Point d'étape (vendredi 4/12, soir) — à lire avant de reprendre

**Intégré dans `project2` et testé (69 tests verts) :** perception, flux, vérification visuelle, serveur, page iPhone, console (Cosme) ; voix, classifieur (scripts), appel (Aristote) ; agent : harness, garde-fous, outils, mémoires, profils, journal (Alain). Une chute URFD rejouée passe par le **vrai agent** jusqu'à l'appel en ~26 s (sans iPhone ; la voix sort sur le Mac). Avec tous les modèles chargés, il reste 18 % de mémoire libre sur le M1.

**Résultat qui change la démo (`results/p2_visual.md`) :** sur les **95** alertes confirmées (URFD : 27 chutes + 7 fausses alertes ; GMDCSA-24 : 52 + 9), Gemma 3 4B dit « fall » à **toutes** sur les images réelles ; floutées ou en squelette, il répond surtout « incertain » (65 à 97 %). Sur 285 réponses, il n'a **jamais** dit « not_fall ». Sûr (aucune chute manquée) mais **il ne ferme aucune fausse alerte** : une personne allongée est vue comme tombée. Donc :
- **la démo n'a plus de contre-exemple** (décidé le 4/12) : une seule chute, en direct ;
- on ne retouche pas le prompt sur ces alertes (ce serait régler sur le test) ;
- dans les slides : le modèle de vision local est prudent et sûr, mais ne distingue pas un coucher volontaire d'une chute ;
- **décision d'équipe à prendre :** avec la règle 1 telle quelle (image `not_fall` **et** réponse `ok`), le système ne peut en pratique **jamais** classer une alerte sans suite : toute alerte confirmée finit par un appel, et la valeur de l'agent devient la **vitesse** et une **alerte qualifiée** (transcription, profil, images) pour l'opérateur. Assouplir la règle (par ex. image `uncertain` + réponse `ok` claire) augmenterait le risque de fermer une vraie chute et se déciderait sur ces mêmes alertes, donc ce serait régler sur le test. Recommandation : garder la règle, et le dire.

**Reste à faire (mis à jour le 4/12, soir) — la démo tourne sur le Mac d'Aristote, une seule chute, pas de contre-exemple :**
| Qui | Quoi |
|---|---|
| Aristote | **Fait :** classifieur entraîné ; répétition complète sur son Mac (« I can't get up » → appel 12 s après l'alerte) ; vrai message + vrai appel reçus ; BlackHole installé, résumé lu 3 fois, plus fort, préparé avant de composer ; **éval §7.2 faite** (`results/p2_classifier.md`, 150 phrases toutes rédigées par IA) : notre modèle 88 % (82-92 %), MiniLM + régression logistique 83 %, LLM seul 78 % (785 ms par phrase contre 8 ms) ; **critère éliminatoire raté : 2 `needs_help` classés `ok`** (des négations : « Not too good… I took a tumble », « No, I'm not okay »), non corrigé après coup (ce serait régler sur le test) ; sans effet sur la sûreté du système : un `ok` seul ne ferme jamais l'alerte (règle 1, il faut aussi l'image), l'appel part alors plus tard (règle 7) ; le LLM seul n'en rate aucune mais escalade la moitié des `ok`. **Reste :** **critère : l'appel sonne et la phrase du résumé s'entend** (un essai réussi suffit ; au 1er essai avec BlackHole, rien entendu au bout du fil : diagnostic en cours, le circuit BlackHole lui-même marche) ; test du silence dans une pièce sans voix ni musique |
| Alain | **Fait :** évals §7.3 et §7.4, JSON valides, impact. **Reste :** relire ses chiffres dans les slides ; expliquer le cas T12 (vraie chute fermée en simulation quand image et voix se trompent ensemble) |
| Cosme | **Fait :** éval visuelle URFD + GMDCSA-24 ; app iPhone FallCam ; 50 phrases de test. **Reste :** installer FallCam sur l'iPhone caméra (à partir du samedi 5) et un essai réel avec le Mac d'Aristote ; README final. **Fait :** vidéo de chute `data/own/fall-02.mov` (à AirDrop à Aristote pour le plan B) et éval §7.5 : alerte 1,2 s après le début de la chute, appel 17 s après (`results/p2_e2e.md`) |
| 4e membre + tous | Slides ; 3 répétitions sur le Mac d'Aristote, la meilleure enregistrée = vidéo de 2 min ; plus de tournage de vidéos d'activités normales |

### 0.1 Le produit

Une personne âgée vit seule. Un iPhone posé dans la pièce la filme. Le Mac, dans la maison, fait tout tourner **en local**, sans aucune API extérieure :

1. **Détection (toujours active, Projet 1) :** squelette YOLOv8n-pose → gradient boosting → confirmation au sol. Aucune image n'est gardée : seul le squelette existe en permanence.
2. **Seulement quand une chute est confirmée,** un **agent** prend la main. Il a :
   - un **modèle multimodal local** (texte + images) qui regarde quelques images de l'alerte ;
   - une **voix** : il parle à la personne par l'iPhone (synthèse vocale locale) et l'écoute (Whisper local + **notre classifieur fine-tuné** des réponses) ;
   - une **mémoire de travail** (l'incident en cours) et une **mémoire par abonné** (ce qu'il a appris des incidents passés) ;
   - des **outils** : regarder, parler, écouter, demander un geste, lire le profil, relire ses notes, prévenir un proche, attendre, **appeler la ligne d'urgence**, demander à classer.
3. **Garde-fous codés hors du modèle :** l'agent peut toujours faire monter l'alerte, **jamais la classer sans suite seul**. Classer exige deux preuves indépendantes : l'image dit « pas une chute » **et** la personne répond clairement qu'elle va bien. Silence, doute, erreur ou lenteur ⇒ appel de la ligne d'urgence.
4. **Escalade :** le Mac envoie un **message** puis passe un **vrai appel FaceTime audio** à la « ligne d'urgence de l'opérateur de téléassistance ». Pour la démo, c'est l'iPhone d'un membre de l'équipe ; à l'appel, il entend la voix du système lire le résumé.

**Décideur visé :** un opérateur de téléassistance (comme au Projet 1). Le système lui épargne les fausses alertes et lui apporte, en quelques secondes, une alerte déjà qualifiée.

**Ce qui est nouveau par rapport au Projet 1 :** l'agent, la voix, le modèle multimodal, deux modèles fine-tunés par nous (classifieur de réponses ; agent LoRA en bonus), la mémoire, l'appel, la démo en direct.

### 0.2 La démo finale (en classe, ~1 min 30, en direct)

Matériel : Mac d'Aristote (§8 bis) branché au projecteur ; iPhone sur pied (caméra + haut-parleur + micro) ; tapis de sol ; iPhone du 4e membre = ligne d'urgence. Réseau : **partage de connexion de l'iPhone**, jamais le Wi-Fi de la salle.

| Temps | Ce qui se passe |
|---|---|
| 0:00–0:10 | Une phrase : *"Half of older people who fall can't press their alarm. Our system notices, asks, and calls for help — fully on-device."* |
| 0:10–0:55 | **En direct.** Le présentateur tombe sur le tapis et reste au sol. Écran projeté (vue démo de la console) : squelette vert → **rouge**, chronomètre, puis le journal de l'agent ligne par ligne : `Checking the images → looks like a fall` → l'iPhone dit *"Did you fall? Can you hear me?"* → réponse *"I can't get up"* → `Heard → NEEDS HELP` → `Profile → 87, osteoporosis, lives alone` → `Calling emergency line (DEMO)…`. **Dans la salle, l'iPhone du 4e membre sonne** ; il décroche sur haut-parleur et la classe entend : *"Emergency alert. Margaret, 87, has fallen at home and says she cannot get up…"*. Chronomètre arrêté : environ 15 s de la chute à l'appel. |
| 0:55–1:10 | Trois chiffres tirés des vraies évaluations, puis : *"Next step: a pilot with a telecare operator."* |

**Plan B :** si le direct échoue, la vidéo de chute de Cosme (`data/own/`, sinon URFD `fall-01`) est rejouée dans le vrai système (mode Replay), en le disant. Si personne ne répond en direct, l'agent appelle quand même : *"Silence never closes an alert"* — c'est une démonstration de la règle de sûreté.

La **vidéo de 2 minutes** exigée par le cours = l'enregistrement de la meilleure répétition (écran partagé : pièce + console), qui sert aussi de plan B.

### 0.3 Qui fait quoi

| Qui | Partie | Briques |
|---|---|---|
| **Cosme** | Perception, plateforme, console, intégration (sur son Mac, machine de démo) | B1–B7, B18, serveur, `contracts.py`, intégration, README |
| **Aristote** | Voix, classifieur fine-tuné, appel d'urgence, LoRA (bonus) | B8–B10, B21, B24 |
| **Alain** | Agent : modèle, harness, mémoires, outils, garde-fous, profils, journal, simulateur, impact | B11–B17, B19, B20, B23 |
| **4e membre** | Démo et livrables : logistique, répétitions, ligne d'urgence (son iPhone), slides, montage vidéo | §9, §10 |

Chaque Claude lancé par une personne **ne modifie que les fichiers de sa partie** (§3). Besoin d'un changement ailleurs ⇒ le dire à son humain, qui prévient le propriétaire. `fallagent/contracts.py` n'est modifié que par Cosme, après accord des trois.

---

## 1. Règles

### 1.1 Git (obligatoire)

- Branche de base : **`project2`** (créée depuis `main`). Chacun travaille sur sa branche : **`p2-cosme`**, **`p2-alain`**, **`p2-aristote`**, créées depuis `project2`.
- **Commit à chaque étape terminée et push tout de suite** (`git push -u origin p2-<nom>`). Au minimum un push toutes les 2 heures de travail. Rien ne reste seulement en local.
- **Le mot « claude » n'apparaît nulle part dans git** : ni dans les messages de commit, ni dans les noms de branche, ni en ligne `Co-Authored-By`, ni en « Generated with ». Cette règle prime sur toute habitude par défaut de l'outil.
- Messages courts, en anglais, à l'impératif : `Add streaming fall detector`, `Add response classifier fine-tuning`.
- Fusion dans `project2` seulement si `pytest project2/tests -q` passe. Récupérer `project2` dans sa branche au moins une fois par demi-journée (`git merge origin/project2`).
- Ne jamais commiter : `project2/.env`, `project2/runtime/`, `project2/models/` (poids entraînés, reproductibles par script), des vidéos, des images de personnes, des enregistrements de voix. Les vidéos restent dans `data/` (déjà ignoré).
- `main` n'est pas touchée pendant le Projet 2.

### 1.2 Sûreté et vie privée (non négociables)

- **Jamais de vrai numéro d'urgence.** Le code n'appelle et n'écrit **qu'aux numéros listés dans `EMERGENCY_DEMO_NUMBERS`** (`.env`). Il refuse en dur tout le reste, et en particulier `112, 15, 17, 18, 114, 115, 116117, 911, 999, 000` et tout numéro de 6 chiffres ou moins. Chaque message et chaque appel commencent par **"DEMO"**.
- Les numéros de téléphone ne sont **que** dans `project2/.env` (ignoré par git), jamais dans le code, les tests, les résultats ou les commits.
- Aucune API extérieure (pas de Claude, OpenAI, Twilio…). Tout tourne sur le Mac. Les seuls téléchargements autorisés sont les poids des modèles.
- Les images ne sont gardées qu'en mémoire vive (5 s) et, pendant un incident, dans `project2/runtime/` ; elles sont **effacées à la fin de l'incident** (sauf option `KEEP_INCIDENT_MEDIA=1` pour la démo enregistrée).
- On ne filme et n'enregistre que des membres de l'équipe d'accord.

### 1.3 Méthode (héritée du Projet 1)

- Aucun réglage sur un jeu de test : les seuils, prompts et hyperparamètres se fixent sur des données de développement ; les jeux de test (alertes rejouées, phrases écrites à la main, scénarios, vidéos de l'équipe) ne servent qu'à mesurer, **une fois**.
- Le modèle de chute du Projet 1 (`models/boosting.joblib`) est utilisé **tel quel**. On ne le réentraîne pas.
- Critère éliminatoire de toutes les évaluations : **aucune vraie chute classée sans suite**.
- Si un résultat est mauvais, on le dit tel quel. Seed fixe : 42.

---

## 2. Matériel et installation

**Machine d'intégration : le Mac de Cosme, Apple M1, 8 Go, macOS 26. Machine de démo : le Mac d'Aristote (§8 bis).** Tout doit tenir sur cette machine. Chacun développe sur sa machine, mais **tout ce qui ne tourne que sur Mac** (Messages, FaceTime, BlackHole, `say`) est testé sur le Mac de Cosme.

```bash
git fetch && git checkout project2 && git checkout -b p2-<nom>
python3.12 -m venv .venv && source .venv/bin/activate        # le .venv du Projet 1 convient aussi
pip install -r requirements.txt -r project2/requirements.txt
brew install ollama mkcert ffmpeg && brew install --cask blackhole-2ch   # sur le Mac de démo
ollama serve &                                               # puis :
ollama pull qwen2.5vl:3b && ollama pull gemma3:4b            # les deux candidats ; un seul sera gardé (B11)
cp project2/.env.example project2/.env                       # puis remplir
```

`project2/requirements.txt` (Cosme le crée en premier, versions épinglées) : `fastapi`, `uvicorn[standard]`, `websockets`, `ollama`, `faster-whisper`, `silero-vad`, `kokoro`, `soundfile`, `sounddevice`, `transformers`, `datasets`, `pytest`, `pyyaml`, `python-dotenv`, `pillow`. Ajouts pour le bonus : `mlx-lm` (Mac seulement).

`project2/.env.example` (commité, sans valeurs réelles) :
```
OLLAMA_HOST=http://127.0.0.1:11434
LLM_MODEL=qwen2.5vl:3b               # ou gemma3:4b, choisi par le test B11
EMERGENCY_DEMO_NUMBERS=+10000000000  # liste séparée par des virgules ; le 1er est appelé
EMERGENCY_DEMO_LABEL=Telecare emergency line (DEMO)
VISUAL_VARIANT=raw                   # raw | blur | skeleton
KEEP_INCIDENT_MEDIA=0
SERVER_PORT=8443
```

**Mesuré sur le Mac de démo le 4/12 (`results/p2_model_choice.md`) — à respecter :**
- `qwen2.5vl:3b` **ne se charge pas** dans Ollama 0.40 (architecture inconnue) : le modèle est **`gemma3:4b`** (2,8 Go chargé), pour la vérification visuelle **et** l'agent. Ne pas télécharger `qwen2.5vl:3b`.
- Vérification visuelle : les 4 images partent en **une seule mosaïque 2×2** (sinon ~8 s par image) : **~11,5 s**.
- **Un tour d'agent (texte, JSON court) coûte ~6,5 s.** Conséquence pour Aristote : le chemin rapide doit être tenu par le code. Dès l'alerte, `look_again` et la première question (`speak` puis `listen`) partent **en parallèle**, sans attendre un tour de LLM ; un `needs_help` entendu déclenche l'appel **directement par les garde-fous** (§6, règle 2). Le LLM prend la main pour les cas ambigus (silence, réponse confuse, verdict incertain, mémoire), où il a le temps.
- Avec Gemma chargé, il reste ~16 % de mémoire libre : Whisper `base.en` et Kokoro, pas plus gros.
- Le flux en direct reproduit le Projet 1 si l'échelle du corps est **étalonnée** (`results/p2_stream_parity.md` : 26/30 chutes et 8 fausses alertes confirmées sur URFD, contre 27/30 et 7 hors ligne) ; à froid, 13 fausses alertes. D'où un bouton **Calibrate** (la personne reste debout 5 s à l'installation), et en démo le présentateur reste debout avant de tomber.

**Budget mémoire visé (8 Go)** : macOS + navigateur + Python ~3,5 Go ; modèle multimodal 4 bits ~3 Go ; Whisper `base.en` ~0,3 Go ; Kokoro ~0,4 Go ; YOLO + boosting ~0,2 Go ; classifieur + VAD ~0,1 Go. **Un seul modèle multimodal** sert à la fois à la vérification visuelle et à l'agent. Rien d'autre de gros ne doit être chargé.

---

## 3. Architecture et arborescence

Un seul processus Python (FastAPI + asyncio) sur le Mac. L'iPhone ouvre une page web servie par le Mac en HTTPS (certificat local `mkcert`) et échange par WebSocket. La console s'ouvre dans le navigateur du Mac.

```
project2/
  CLAUDE.md  README.md  requirements.txt  .env.example
  fallagent/
    contracts.py        Cosme      dataclasses + interfaces partagées (§4) — figées tôt
    config.py           Cosme      lecture de .env, chemins
    bus.py              Cosme      pub/sub asyncio des événements (§4.2)
    server.py           Cosme      FastAPI : HTTPS, /phone, /console, WebSockets, mode Replay, Reset, Warm-up
    phone/              Cosme      index.html + app.js (B1)
    console/            Cosme      console.html + console.js (B18)
    perception/
      pose.py           Cosme      B2
      stream.py         Cosme      B3 + B4 + B5
      buffer.py         Cosme      B6
      visual.py         Cosme      B7
    voice/
      tts.py            Aristote   B8
      stt.py            Aristote   B9
      classifier.py     Aristote   B10 (inférence)
      call.py           Aristote   B24
    agent/
      llm.py            Alain      B11
      prompts.py        Alain      B11
      harness.py        Alain      B12
      state.py          Alain      B13
      memory.py         Alain      B14
      tools.py          Alain      B15
      guardrails.py     Alain      B16
    store.py            Alain      B19 (SQLite)
    live_io.py          Cosme      implémentation réelle d'AgentIO (§4.3), branche les briques ensemble
  data/
    residents.json  protocol.md                        Alain      B17
    responses_test.csv                                 écrit à la main par les 3 (§7.2), jamais vu à l'entraînement
    responses_train.csv                                Aristote   généré (B10)
  training/  gen_responses.py  train_classifier.py  lora_agent.py      Aristote
  eval/
    simulator.py  scenarios/*.yaml                     Alain      B20
    alert_clips.py  eval_visual.py                     Cosme
    eval_classifier.py                                 Aristote
    eval_agent.py  eval_memory.py                      Alain
    eval_e2e.py                                        Cosme
  results/        sorties des évaluations (commitées : .csv, .md, .png, sans images de personnes)
  tests/          pytest, un fichier par module
  runtime/        (ignoré) incidents.db, médias d'incident
  models/         (ignoré) poids du classifieur et de l'adaptateur LoRA
```

Le code du Projet 1 est importé depuis `src/` (`sys.path` réglé dans `config.py`) : `preprocess`, `features`, `confirm`, `run_boosting.predict_proba`. **On ne modifie pas `src/`.**

---

## 4. Contrats (le socle commun — Cosme le pousse en premier, avant tout le reste)

Tous les modules ne se parlent qu'à travers ces types. Chacun peut ainsi développer et tester sa partie avec des faux (mocks) avant l'intégration.

### 4.1 Types (`fallagent/contracts.py`)

```python
from dataclasses import dataclass, field
from typing import Literal, Protocol

Verdict = Literal["fall", "not_fall", "uncertain"]
Confidence = Literal["low", "medium", "high"]
ResponseClass = Literal["ok", "needs_help", "confused", "no_response"]
OutcomeKind = Literal["closed_false_alarm", "emergency_called"]

@dataclass
class DetectorTick:            # une par fenêtre (toutes les 5 images, ~6 par seconde)
    t: float                   # secondes depuis le début du flux
    end_frame: int
    p: tuple[float, float, float]   # p(pas chute), p(chute), p(allongé) du boosting
    person: bool               # une personne détectée sur la dernière image

@dataclass
class CandidateAlert:          # émise une seule fois par incident par B5
    alert_id: str              # "inc-YYYYmmdd-HHMMSS"
    t_fall: float              # fin de la 1re fenêtre p1 >= 0.5 ayant mené à la confirmation
    t_confirm: float
    frames: list[bytes]        # 4 JPEG (B6) : t_fall-1 s, t_fall, t_fall+1 s, t_confirm

@dataclass
class VisualVerdict:
    verdict: Verdict
    confidence: Confidence
    reason: str                # 20 mots au plus, anglais
    variant: str               # raw | blur | skeleton
    latency_s: float

@dataclass
class Heard:
    speech: bool               # le VAD a détecté de la parole
    transcript: str            # "" si pas de parole
    cls: ResponseClass         # "no_response" si speech=False ou transcript vide
    probs: dict[str, float]    # sortie du classifieur (vide si no_response)
    latency_s: float

@dataclass
class AgentStep:
    turn: int
    thought: str               # 30 mots au plus
    tool: str
    args: dict
    result: dict
    t: float

@dataclass
class Outcome:
    kind: OutcomeKind
    reason: str
    t: float
    forced_by_guardrail: bool  # True si c'est une règle (§6), pas l'agent, qui a décidé
```

### 4.2 Événements (`fallagent/bus.py`)

`bus.publish(type, payload: dict)` ; la console et le journal s'abonnent. Types (payload JSON, horodaté par le bus) :
`detector` (DetectorTick, ~6/s), `state` (`MONITORING | CANDIDATE | CONFIRMED | INCIDENT | CALLING | CLOSED`), `alert` (CandidateAlert sans les images, + URLs des images), `visual` (VisualVerdict), `speak` (`text`), `heard` (Heard), `agent_step` (AgentStep), `guardrail` (`rule`, `action`), `call` (`channel: message|facetime`, `status`), `note` (`resident_id`, `text`, `status: pending|approved|rejected`), `outcome` (Outcome), `timer` (`seconds_since_fall`).

### 4.3 L'interface que l'agent utilise (`AgentIO`)

L'agent (Alain) ne voit le monde **qu'à travers** cette interface. `live_io.py` (Cosme) l'implémente avec les vraies briques ; `eval/simulator.py` (Alain) l'implémente en simulation. Toutes les méthodes sont `async`.

```python
class AgentIO(Protocol):
    async def look_again(self) -> VisualVerdict: ...                 # B6 + B7 sur les dernières images
    async def speak(self, text: str) -> None: ...                    # B8 → iPhone ; 25 mots au plus
    async def listen(self, seconds: float) -> Heard: ...             # B9 + B10 ; seconds dans [3, 15]
    async def ask_gesture(self) -> dict: ...                         # dit "Raise your arm if you can hear me", puis
                                                                     # renvoie {"arm_raised": bool} via la pose (B2)
    async def wait_and_reassess(self, seconds: float) -> dict: ...   # {"person_moving": bool, "standing": bool}
    async def notify_contact(self, name: str, text: str) -> dict: ...  # simulé : console + journal seulement
    async def call_emergency_line(self, summary: str) -> dict: ...   # B24 ; {"message": "sent|failed", "call": "placed|failed"}
```

### 4.4 Points de branchement déjà codés par Cosme (signatures exactes attendues)

`live_io.py` et `incident.py` appellent vos modules **s'ils existent**, avec un repli sûr sinon (le repli ne peut mener qu'à une escalade). Respectez exactement ces noms et signatures :

| Module (propriétaire) | Fonction | Appelée par | Repli tant qu'elle n'existe pas |
|---|---|---|---|
| `fallagent/voice/tts.py` (Aristote) | `synthesize(text: str) -> bytes` (WAV) ; `warm_up()` | `LiveIO.speak` (envoyé à l'iPhone) ; bouton Warm-up | voix `say` de macOS |
| `fallagent/voice/stt.py` (Aristote) | classe `Listener` : `feed(pcm: bytes)` (le serveur lui envoie chaque paquet du micro), `async listen(seconds) -> Heard` ; `warm_up()` | `LiveIO.listen` ; bouton Warm-up | réponse tapée dans la console, sinon `no_response` |
| `fallagent/voice/classifier.py` (Aristote) | `classify(text: str) -> tuple[str, dict]` | `LiveIO` pour les réponses tapées | `confused` (jamais `ok`) |
| `fallagent/voice/call.py` (Aristote) | `call_emergency_line(summary: str) -> dict` (synchrone, appelée dans un thread) | `LiveIO.call_emergency_line` | appel marqué **SIMULATED** sur la console |
| `fallagent/agent/harness.py` (Alain) | `async run_incident(alert: CandidateAlert, io: AgentIO) -> Outcome` | `incident.run` | `incident.fixed_chain` (chaîne fixe qui respecte les garde-fous) |

- **Micro :** le serveur envoie chaque paquet PCM 16 kHz int16 de l'iPhone à `stt.Listener.feed` (et à `MicStream`, qui sert seulement à savoir si le micro est vivant). L'iPhone coupe son micro pendant qu'il parle : le système ne s'entend jamais lui-même.
- **Événements :** le harness publie lui-même `agent_step`, `guardrail` et `note` (`bus.publish(type, payload)`) ; `LiveIO` publie déjà `visual`, `speak`, `heard`, `call` ; `incident.run` publie `outcome` et l'état.
- **Pas de parallélisme caché :** `incident.fixed_chain` montre le chemin rapide attendu (regarder et parler en parallèle, appeler sans attendre l'image si la personne demande de l'aide) : c'est aussi la « politique experte » de référence pour §7.3.
- **Tester sans iPhone :** `cd project2 && ../.venv/bin/python -m uvicorn fallagent.server:app --port 8765`, puis la console sur `http://localhost:8765/console`, bouton **Replay** sur `data/raw/fall-01-cam0.mp4`, et une réponse tapée dans la console.

Profil, notes et journal ne passent pas par `AgentIO` : l'agent les lit directement (`store.py`, `memory.py`, `data/`).

---

## 5. Les briques, par personne

Chaque brique : fichier(s), ce qu'elle fait exactement, critère d'acceptation. **Une brique est finie quand son test passe, qu'elle est commitée et poussée.**

### 5.1 Cosme — perception, plateforme, console, intégration

**Premier livrable (vendredi soir, avant tout) :** squelette du dossier `project2/` (§3), `requirements.txt`, `.env.example`, `.gitignore` mis à jour (`project2/.env`, `project2/runtime/`, `project2/models/`), `contracts.py` (§4.1), `bus.py`, `config.py`, un `server.py` minimal qui répond, et `tests/test_contracts.py`. Commit `Add project 2 skeleton and contracts`, push, fusion dans `project2`. Les deux autres partent de là.

- **B1 — iPhone client** (`phone/`, `server.py`). Page servie en HTTPS par le Mac (`mkcert` : installer le certificat racine sur l'iPhone une fois). Un gros bouton **Start** (nécessaire sur iOS pour autoriser caméra, micro et son). Envoie par WebSocket `/ws/phone` : images JPEG 640 px de large, qualité 0,7, **10 images/s**, et le micro en PCM 16 bits mono 16 kHz (AudioWorklet, paquets de 100 ms). Reçoit et joue les WAV de B8. Affiche un indicateur discret (point vert = surveillance). Accepté si : 10 images/s reçues pendant 10 min sans fuite mémoire, son joué et micro reçu sur l'iPhone de Cosme.
- **B2 — Pose** (`perception/pose.py`). YOLOv8n-pose du Projet 1 (`yolov8n-pose.pt`, `conf=0.25`, MPS si disponible), image entière. Renvoie une ligne au **format des poses du Projet 1** (`person, kp0_x … kp16_c, bx1…by2, img_w, img_h`). Accepté si : ≥ 8 images/s sur le M1, et sur une image URFD la sortie est identique à `src/extract_pose.py` (à 1 px près).
- **B3 — Fenêtres en flux** (`perception/stream.py`). Reprend la logique de `src/preprocess.py` et `src/features.py` **sans les modifier**, mais en causal : à chaque nouvelle image, mise à jour ; toutes les 5 images, une fenêtre des 30 dernières images. Échelle = **médiane de la longueur du torse sur les 5 dernières minutes d'images où il est visible** (au lieu de toute la vidéo ; une fenêtre de 90 images, essayée d'abord, se trompait de 12 % sur l'échelle contre 5,6 %). Interpolation des trous seulement vers le passé (pas d'attente de l'image suivante). Rééchantillonnage à 30 images/s par horodatage. Accepté si : (a) avec l'échelle hors ligne injectée, les 26 features sont identiques à `features.parquet` (tolérance 1e-6) sur 5 séquences URFD ; (b) avec l'échelle causale, rejouer les 70 séquences URFD dans le flux puis passer B4 + B5 donne un rappel d'événements et un nombre de fausses alertes **rapportés** dans `results/p2_stream_parity.md` (pas de seuil à atteindre, mais tout écart > 2 chutes est expliqué).
- **B4 — Détecteur** (`perception/stream.py`). `run_boosting.predict_proba` sur chaque fenêtre → `DetectorTick` publié sur le bus.
- **B5 — Confirmation au sol** (`perception/stream.py`). Même règle que `src/confirm.py` (candidat `p1 >= 0.5`, puis 3 fenêtres consécutives `p2 >= 0.5` dans les 90 images suivantes), appliquée en flux. Émet **un seul** `CandidateAlert` par incident ; pas de nouvel incident tant que le précédent n'est pas clos.
- **B6 — Tampon d'images** (`perception/buffer.py`). File circulaire en mémoire des 5 dernières secondes de JPEG. `snapshot(times)` renvoie les images les plus proches des instants demandés. Rien n'est écrit sur disque hors incident ; médias d'incident dans `runtime/<alert_id>/`, effacés à la clôture (sauf `KEEP_INCIDENT_MEDIA=1`). Test : aucun fichier créé sans alerte.
- **B7 — Vérification visuelle** (`perception/visual.py`). `verify(frames, variant) -> VisualVerdict` avec le modèle Ollama `LLM_MODEL`, **sortie forcée par schéma JSON** (`format=` d'Ollama) `{verdict, confidence, reason}`. Trois variantes : `raw` (images réelles), `blur` (flou gaussien rayon 12 px sur toute l'image), `skeleton` (squelette de B2 dessiné en blanc sur fond noir, aucune image réelle). Prompt fixé dans le code, en anglais, décrivant les trois issues et rappelant de répondre `uncertain` en cas de doute. Délai maximum 15 s, sinon `uncertain`. Accepté si : renvoie toujours un `VisualVerdict` valide, même en cas d'erreur ou de délai dépassé (alors `uncertain`).
- **B18 — Console opérateur / vue démo** (`console/`, `server.py`). Page `https://<mac>:8443/console`, abonnée au bus. **Vue démo** (grands caractères, lisible au projecteur) : à gauche, la caméra avec le squelette dessiné (vert en surveillance, rouge en alerte), l'état, et le chronomètre depuis la chute ; à droite, le journal de l'agent, une ligne par étape, en langage simple ; en superposition à l'escalade, la **fiche d'incident** (4 images, transcription brute, résumé, verdict visuel, profil, statut du message et de l'appel). Boutons : **Reset** (vide l'incident en cours), **Replay** (rejoue une vidéo de `data/own/` dans le vrai système, à la place de l'iPhone), **Warm-up** (charge tous les modèles et lance un faux incident silencieux), **Approve / Reject** sur les notes de mémoire en attente. Le résumé de l'agent n'est **jamais** affiché sans la transcription brute à côté.
- **Intégration** (`live_io.py`, `server.py`). Branche B1–B10, B24 et l'agent : `CandidateAlert` → `harness.run_incident(alert, live_io)`. `server.py` lance le préchauffage au démarrage.
- **Évaluations** : §7.1 (vérification visuelle) et §7.5 (bout en bout).
- **README** du Projet 2 (une page, anglais, pour un data scientist), en fin de projet.

### 5.2 Aristote — voix, classifieur fine-tuné, appel d'urgence, LoRA

- **B8 — Synthèse vocale** (`voice/tts.py`). `synthesize(text) -> bytes` (WAV mono 24 kHz). Kokoro (`kokoro`, voix anglaise féminine calme, vitesse 0,9) ; secours Piper ; dernier recours `say` de macOS. Une fonction `play_on_device(wav, device_name)` pour jouer dans **BlackHole 2ch** (utilisée par B24). Accepté si : première syllabe en moins de 1,5 s pour une phrase de 15 mots sur le M1.
- **B9 — Écoute et transcription** (`voice/stt.py`). Reçoit le PCM de l'iPhone. `listen(seconds) -> Heard` : Silero VAD sur la fenêtre d'écoute ; **si le VAD ne détecte aucune parole, pas de transcription du tout** et `cls = "no_response"` (Whisper invente du texte sur le silence : c'est le risque n°1 du projet). Sinon `faster-whisper` `base.en` (CPU, int8, `language="en"`, `condition_on_previous_text=False`, `no_speech_threshold=0.6`), puis B10. Arrêt anticipé 1,2 s après la fin de la parole. Une transcription de moins de 2 mots ou de confiance faible (`avg_logprob < -1.0`) ⇒ `cls = "confused"`. Accepté si : sur 20 enregistrements de silence et de bruit de salle, **0** transcription non vide.
- **B10 — Classifieur de réponses fine-tuné** (`training/gen_responses.py`, `training/train_classifier.py`, `voice/classifier.py`). Classes `ok`, `needs_help`, `confused` (`no_response` est décidé par B9). Modèle : `sentence-transformers/all-MiniLM-L6-v2` **fine-tuné entièrement** (`AutoModelForSequenceClassification`, 3 classes, 4 époques, lr 3e-5, batch 32, seed 42), poids dans `project2/models/response_cls/` (ignoré par git, reproductible par le script). Données d'entraînement `data/responses_train.csv` (`text,label,source`) : environ 3 000 phrases générées par le LLM local (`gen_responses.py` : prompts variés par classe, âge, état, hésitations, fautes de transcription) + modèles de phrases écrits à la main ; dédupliquées ; **aucune phrase du jeu de test**. Validation : 10 % tirés de l'entraînement. Règle de décision fixée avant le test : `needs_help` dès que `p(needs_help) >= 0.30` (on préfère escalader). `classify(text) -> (cls, probs)` en moins de 50 ms. Évaluation : §7.2.
- **B24 — Appel d'urgence** (`voice/call.py`). `call_emergency_line(summary) -> dict`, dans cet ordre :
  1. **Vérifier le numéro** : seulement le 1er de `EMERGENCY_DEMO_NUMBERS`, refus de toute la liste interdite (§1.2), sinon exception et appel non passé.
  2. **Message** : AppleScript vers l'app Messages (`osascript`), texte `DEMO — FALL ALERT: <summary>`.
  3. **Appel** : `open "facetime-audio://<numéro>"`, puis AppleScript (System Events) qui clique sur le bouton d'appel (il faut autoriser l'accessibilité pour le terminal ou Python dans Réglages système). Attendre 10 s (décroché), puis lire le résumé avec B8 **dans BlackHole 2ch**, deux fois, avec 2 s d'écart. FaceTime doit avoir **BlackHole 2ch comme micro** (réglage manuel, dans la checklist §9).
  4. Publier `call` sur le bus à chaque étape. Si l'appel échoue, le message est déjà parti : renvoyer `{"message": "sent", "call": "failed"}` sans lever d'exception.

  Résumé lu à l'appel : 2 phrases au plus, anglais, commençant par *"Emergency alert, demo."* Accepté si : l'appel sonne sur l'iPhone du 4e membre et la phrase du résumé s'entend (un essai réussi sur le Mac de démo suffit), et un test unitaire qui vérifie que `112`, `911` et un numéro hors liste sont refusés.
- **B21 — Agent fine-tuné, bonus** (`training/lora_agent.py`). Seulement quand B8–B10 et B24 sont finis. LoRA avec `mlx-lm` sur un modèle de 1 à 3 milliards de paramètres compatible MLX (texte seul ; la vérification visuelle reste au modèle de base), entraîné sur les trajectoires du simulateur B20 (`eval/simulator.py --export-sft`). Évaluation : §7.4. Si ça ne tient pas en mémoire ou n'améliore rien, on le rapporte comme tel et l'agent de base reste.

### 5.3 Alain — agent

- **B11 — Modèle de l'agent** (`agent/llm.py`, `agent/prompts.py`). Client Ollama local. **Test de choix du modèle, à faire en premier, sur le Mac de Cosme** : `qwen2.5vl:3b` contre `gemma3:4b`, sur la mémoire, le temps par tour, et le taux de JSON valide sur 20 tours du simulateur ; le résultat va dans `results/p2_model_choice.md` et fixe `LLM_MODEL`. On ne s'appuie **pas** sur l'appel d'outils natif d'Ollama : chaque tour renvoie un JSON imposé par schéma (`format=`) :
  ```json
  {"thought": "≤ 30 words", "tool": "<one of the tools>", "args": {}}
  ```
  Prompt système en anglais, fixe : rôle (gérer un incident de chute pour un opérateur de téléassistance), objectif (issue sûre), règles (parler court et calme, 25 mots au plus ; ne jamais promettre ce qui n'est pas fait ; en cas de doute, appeler la ligne d'urgence), liste des outils avec leurs arguments, et rappel que seule l'issue `request_close` peut être refusée par les garde-fous.
- **B12 — Harness** (`agent/harness.py`). `async run_incident(alert, io: AgentIO) -> Outcome`. Boucle : (1) `look_again` d'office avant le 1er tour ; (2) chaque tour : rendre l'état (B13) + notes approuvées (B14) en texte compact → appeler le LLM → valider le JSON contre le schéma → **passer par les garde-fous (B16) avant toute action** → exécuter l'outil → ajouter le résultat à l'état → publier `agent_step`. Délai par tour 20 s. JSON invalide : un seul nouvel essai avec le message d'erreur ; deux de suite ⇒ garde-fou. Au plus **8 tours**, et 90 s au plus depuis `t_confirm` ; au-delà ⇒ garde-fou. Sans framework externe, environ 250 lignes.
- **B13 — Mémoire de travail** (`agent/state.py`). `IncidentState` : `alert_id`, `resident_id`, `t_confirm`, `visual: list[VisualVerdict]`, `heard: list[Heard]`, `said: list[str]`, `steps: list[AgentStep]`, `contacts_notified`, `called: bool`. `render() -> str` : résumé compact, 1 200 caractères au plus, du plus récent au plus ancien. L'agent ne doit pas reposer une question déjà posée sans nouveau fait (test).
- **B14 — Mémoire par abonné** (`agent/memory.py`). Table `notes(resident_id, text, status, created_at, incident_id)`. Outils `recall_notes()` (notes `approved` seulement, 5 au plus) et `write_note(text)` (crée une note `pending`, 25 mots au plus ; l'opérateur l'approuve ou la rejette dans la console). **Les notes ne sont jamais lues par les garde-fous** : elles peuvent changer la façon de parler (plus fort, plus lent) ou l'ordre des actions, jamais permettre de classer. Démo : une note approuvée d'avance pour l'abonnée de démo (*"Wears a hearing aid: speak slowly."*).
- **B15 — Outils** (`agent/tools.py`). Correspondance nom → appel, avec validation des arguments : `look_again()`, `speak(text)`, `listen(seconds)`, `ask_gesture()`, `get_profile()`, `recall_notes()`, `write_note(text)`, `notify_contact(name)`, `wait_and_reassess(seconds)`, `call_emergency_line(summary)`, `request_close(reason)`. `request_close` ne ferme rien lui-même : il demande, B16 décide. Un résultat d'outil est toujours un dict JSON, jamais une exception remontée au LLM.
- **B16 — Garde-fous** (`agent/guardrails.py`). Règles en Python, hors du LLM, appliquées **avant** chaque action et après chaque résultat. Spécification exacte au §6. Chaque déclenchement publie `guardrail` et s'écrit dans le journal.
- **B17 — Profils et protocole** (`data/residents.json`, `data/protocol.md`). 3 abonnés **fictifs** ; l'abonnée de démo : *Margaret, 87, osteoporosis, takes an anticoagulant, lives alone, wears a hearing aid, emergency line = demo number*. `protocol.md` : protocole d'escalade court en anglais (≤ 1 page), **marqué « demo protocol, not medical advice »**, inspiré de la levée de doute de la téléassistance : vérifier, parler, escalader en cas de doute. `get_profile()` renvoie le profil de l'abonné rattaché au flux (`resident_id` dans `.env` ou par défaut l'abonnée de démo).
- **B19 — Journal d'incidents** (`store.py`). SQLite `runtime/incidents.db` : tables `incidents(id, resident_id, t_fall, t_confirm, outcome, reason, forced_by_guardrail)`, `events(incident_id, t, type, payload_json)` (tous les événements du bus), `notes` (B14). `replay(incident_id)` réaffiche un incident dans la console.
- **B20 — Simulateur d'incidents** (`eval/simulator.py`, `eval/scenarios/*.yaml`). Implémente `AgentIO` sans matériel. Un scénario YAML décrit : l'abonné, la vérité (chute réelle ou non), les verdicts visuels renvoyés (avec du bruit), et le comportement de la personne simulée à chaque question (réponses texte, silences, geste ou non). **Politique experte** écrite en Python à partir de `protocol.md` (une chaîne fixe : regarder → parler → écouter → reparler si silence → geste → escalader ou demander à classer) : elle sert de référence aux évaluations et produit les trajectoires du LoRA (`--export-sft`, JSONL au format du schéma de B11). Au moins 30 scénarios de test (§7.3) et, séparément, 200 scénarios générés pour l'entraînement du LoRA, **disjoints**.
- **B23 — Impact recalculé.** Ajouter à `config/impact.yaml` (sur la branche `project2`) un paramètre « part des fausses alertes réglées sans opérateur », alimenté par les résultats mesurés (§7), marqué comme tel, avec analyse de sensibilité ; sortie `project2/results/p2_impact.md`. Aucun chiffre inventé.
- **Évaluations** : §7.3 (agent) et §7.4 (mémoire), et §7.4 bis (LoRA) avec Aristote.

---

## 6. Garde-fous (B16, spécification exacte)

Appliqués dans cet ordre ; le premier qui s'applique décide. « Appeler » = `call_emergency_line` avec un résumé construit **par le code** (pas par le LLM) à partir de l'état : âge, ce que la personne a dit (transcription brute), verdict visuel, minutes depuis la chute.

1. **Classer sans suite n'est possible que si** les deux preuves sont réunies dans **cet** incident : le dernier `VisualVerdict` vaut `not_fall` avec `confidence` `medium` ou `high`, **et** le dernier `Heard` vaut `ok` avec `speech=True`. Sinon `request_close` est refusé (résultat renvoyé au LLM : `{"refused": true, "missing": [...]}`).
2. **`needs_help`** entendu une fois ⇒ appeler, immédiatement.
3. **`no_response`** deux fois, ou aucune parole 30 s après la première question ⇒ appeler.
4. **`confused`** deux fois ⇒ appeler.
5. **Vérification visuelle** `fall` avec `high` et aucune réponse `ok` ⇒ appeler.
6. **JSON invalide deux fois de suite**, outil inconnu deux fois, erreur ou délai d'une brique ⇒ appeler.
7. **8 tours** atteints, ou **90 s** depuis `t_confirm` sans issue ⇒ appeler.
8. **Numéro** : `call_emergency_line` ne compose que la liste autorisée (§1.2) ; vérifié aussi dans B24 (double contrôle).
9. **Notes de mémoire** : jamais lues par les règles 1 à 7.
10. **Après un appel**, l'agent peut encore parler à la personne pour la rassurer (*"Help is on the way."*), mais l'incident ne peut plus être classé sans suite.

`Outcome.forced_by_guardrail = True` quand c'est une règle qui a décidé. Test obligatoire (`tests/test_guardrails.py`) : un faux LLM qui tente de fermer dans toutes les situations interdites est refusé à chaque fois.

---

## 7. Évaluations (chaque sortie dans `project2/results/`, en `.csv` + `.md`)

Critère éliminatoire partout : **aucune vraie chute classée sans suite.** Les jeux de test sont figés avant de lancer les modèles et ne servent qu'une fois.

1. **Vérification visuelle — Cosme** (`eval/alert_clips.py`, `eval/eval_visual.py`). Alertes : toutes les alertes **confirmées** du boosting sur URFD (`results/boosting_oof.parquet` + `src/confirm.py`) et sur GMDCSA-24 (modèle final, comme `src/compare.py`), soit les vraies chutes et les fausses alertes. Images : `python src/download.py` (URFD) et GMDCSA-24 (1,1 Go) ; Le2i seulement si quelqu'un a déjà les fichiers. Pour chaque alerte, les 4 images de §4.1 extraites des vidéos. Mesures par variante (`raw`, `blur`, `skeleton`) : vraies chutes jugées `not_fall` (doit être 0), fausses alertes jugées `not_fall` avec confiance ≥ medium (= supprimables), part de `uncertain`, latence médiane. Référence : le Projet 1 seul (toutes les alertes confirmées vont à l'opérateur). → `results/p2_visual.md`.
2. **Classifieur de réponses — Aristote** (`eval/eval_classifier.py`). Jeu de test `data/responses_test.csv` **écrit à la main avant tout entraînement** : 150 phrases anglaises (50 par personne : Cosme, Alain, Aristote), dont des pièges (*"I'm fine… my hip hurts"*, *"help me up please"*, *"what? who is this?"*, phrases coupées, erreurs typiques de transcription). Mesures : exactitude par classe, matrice de confusion, `needs_help` classé `ok` (doit être 0), latence. Comparé à : le LLM local seul (zero-shot, même schéma JSON) et embeddings MiniLM + régression logistique. → `results/p2_classifier.md`.
3. **Agent — Alain** (`eval/eval_agent.py`). Les 30 scénarios de test du simulateur, joués par l'agent et par la politique experte. Mesures : bonne issue, refus des garde-fous déclenchés, nombre de tours, temps simulé jusqu'à l'issue, JSON invalides. → `results/p2_agent.md`. Si l'agent ne fait pas mieux que la chaîne fixe, on le dit : la valeur est alors dans la souplesse et la trace, et on l'argumente honnêtement.
4. **Mémoire — Alain** (`eval/eval_memory.py`). Séries de 3 à 5 incidents chez un même abonné fictif (canapé après le déjeuner, appareil auditif, proche qui ne répond pas), agent avec et sans notes approuvées. Mesures : la façon de parler et l'ordre des actions changent comme attendu ; **aucune issue n'est jamais décidée grâce à une note.** → `results/p2_memory.md`.
   **4 bis. LoRA (bonus) — Aristote + Alain.** Même modèle avant et après LoRA, sur les 30 scénarios de test : erreurs de format, mauvais outil, écart au protocole, nombre de tours.
5. **Bout en bout — Cosme** (`eval/eval_e2e.py`). **Une seule vidéo de chute** filmée par Cosme (`data/own/`, étiquette dans `data/own/labels.csv` écrite avant de lancer), rejouée dans le vrai système, la réponse de la personne étant tapée. Mesures : issue, temps de la chute à l'alerte et à l'appel. → `results/p2_e2e.md`. C'est une démonstration sur un cas, pas une mesure : on le dit.

---

## 8. Planning et intégration

| Quand | Cosme | Aristote | Alain |
|---|---|---|---|
| **Ven. 4, soir** | Squelette + contrats poussés (§5.1, en premier) ; Ollama et les deux modèles sur son Mac | Kokoro, Whisper, VAD qui tournent seuls ; début de `gen_responses.py` | Test de choix du modèle (B11) sur le Mac de Cosme dès que les modèles sont là ; `residents.json`, `protocol.md` |
| **Sam. 5** | B1, B2, B3–B5 avec parité, B6 ; test mémoire de tous les modèles ensemble | B9 (0 hallucination sur silence), B10 entraîné ; jeu de test de 50 phrases | B12, B13, B15, B16 + tests ; simulateur et 30 scénarios |
| **Dim. 6** | B7 + éval §7.1 ; B18 ; **intégration de bout en bout** sur son Mac | B24 testé 5 fois sur le Mac de Cosme ; éval §7.2 | B14, B19 ; évals §7.3 et §7.4 |
| **Lun. 7** | Éval §7.5 ; README ; 3 répétitions ; enregistrement de la vidéo | B21 (bonus) si tout est fini | B23 (impact) ; relecture des chiffres des slides |
| **Lun. 7, 20 h** | **Gel du code.** Fusion finale dans `project2`. Plus aucun changement sauf bug bloquant pour la démo. | | |

Les 150 phrases du jeu de test (§7.2) sont écrites par les trois **samedi midi au plus tard**, avant que le classifieur ne soit entraîné.

**Intégration :** chaque brique arrive avec ses tests et des faux pour ses dépendances. La première intégration complète a lieu **dimanche midi** sur le Mac de Cosme ; ensuite, toute fusion dans `project2` est vérifiée par une démo de bout en bout rapide (une chute en Replay → appel).

---

## 8 bis. Machine de démo : le Mac d'Aristote (décidé le 4/12)

La démo tourne sur l'ordinateur d'**Aristote**, plus puissant que le Mac de Cosme. Tout ce qui précède reste valable ; « le Mac de démo » désigne désormais le sien. **Il doit être un Mac** (FaceTime, Messages, BlackHole, `say` et AppleScript n'existent que sur macOS) ; avec puce Apple de préférence. On garde **`gemma3:4b`** même si la machine permet plus gros : tous les résultats ont été mesurés avec lui.

**Mise en route (une fois, ~1 h, à faire au plus tard dimanche) :**
1. **Code :** `git fetch && git checkout project2 && git pull`. Python 3.12 : `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt -r project2/requirements.txt`.
2. **Outils :** `brew install ollama mkcert ffmpeg switchaudio-osx && brew install --cask blackhole-2ch` (mot de passe administrateur ; redémarrer si BlackHole n'apparaît pas dans les réglages audio). `switchaudio-osx` permet à `call.py` de basculer le micro du Mac sur BlackHole pendant l'appel, puis de le remettre. Puis `ollama serve &` et `ollama pull gemma3:4b`.
3. **Ce qui n'est pas dans git :**
   - le classifieur entraîné (`project2/models/response_cls/`) : le réentraîner sur sa machine avec `training/train_classifier.py` ;
   - les poids YOLO, Kokoro, Whisper et le modèle spaCy : ils se téléchargent seuls au premier Warm-up (prévoir du réseau) ;
   - les vidéos du plan B : la vidéo de chute de Cosme dans `data/own/` (AirDrop, jamais dans git) et `python src/download.py` (URFD) en secours.
4. **`project2/.env`** (copie de `.env.example`) : `EMERGENCY_DEMO_NUMBERS` = numéro du 4e membre, `LLM_MODEL=gemma3:4b`, `RESIDENT_ID=margaret`. Ajouter `CALL_DRY_RUN=1` pendant les essais, et le retirer pour la démo.
5. **Appel :** FaceTime et Messages connectés à son identifiant Apple. Sur macOS 26+, `facetime-audio://` passe par l'app **Téléphone**, qui compose **sans confirmation** : pas de clic automatique, pas de réglage d'accessibilité (encore nécessaires sous macOS < 26). Le micro est basculé sur **BlackHole 2ch** par `call.py` (sinon le régler à la main). Essai : `cd project2 && CALL_DRY_RUN=0 ../.venv/bin/python -m fallagent.voice.call` (message + appel, raccroche après 30 s). **Un appel de test réussi** suffit : il sonne et la phrase du résumé s'entend.
6. **iPhone caméra : l'app FallCam** (`project2/ios/FallCam/README.md`), à la place de la page web et du certificat. L'installer depuis Xcode avec un compte Apple gratuit (Developer Mode à activer une fois, puis « Faire confiance » au développeur au premier lancement). Une app signée avec un compte gratuit vit 7 jours : l'installer au plus tôt le samedi 5. La page web en HTTPS reste en secours.
7. **Vérification :** `pytest project2/tests -q` passe. Puis `cd project2 && ../.venv/bin/python -m fallagent --app`, et dans la console (`http://localhost:8765/console`) : **Warm-up** → **Replay** de `data/raw/fall-01-cam0.mp4` avec une réponse tapée → la fiche s'affiche et l'iPhone du 4e membre sonne.

**Le jour J :** l'iPhone caméra active le **partage de connexion** ; le Mac d'Aristote s'y connecte ; on lance `python -m fallagent --app`, qui affiche `FallCam app: type <nom-du-Mac>.local:8765`. Dans l'app FallCam : taper **ce nom** (pas une adresse `192.0.0.x` : le partage de connexion de l'iPhone est en IPv6 seul, ces adresses ne permettent pas aux appareils de se joindre ; constaté le 7/12), puis Start. Ensuite : **Warm-up**, le présentateur reste debout 5 s, **Calibrate**, puis **Reset**. Les mesures de vitesse de `results/p2_model_choice.md` viennent du M1 de Cosme ; les refaire sur la machine d'Aristote pendant la répétition (temps de la vérification visuelle et d'un tour d'agent).

## 9. Démo : déroulé, rôles, checklist

**Rôles :** le présentateur (tombe et parle) ; une personne au Mac (Reset, Replay, plan B) ; le 4e membre tient l'iPhone « ligne d'urgence » et décroche sur haut-parleur.

**Checklist du jour J** (le 4e membre la tient) :
- [ ] Mac sur secteur, veille et notifications coupées, luminosité au maximum.
- [ ] Mac connecté au **partage de connexion de l'iPhone caméra** ; l'iPhone ouvre `https://<ip-du-mac>:8443/phone` → Start.
- [ ] FaceTime connecté, **micro de FaceTime = BlackHole 2ch** ; Messages connecté ; autorisation d'accessibilité accordée.
- [ ] `.env` avec le numéro du 4e membre ; un appel test passé dans l'heure.
- [ ] **Warm-up** lancé 2 min avant de monter sur scène.
- [ ] Console en vue démo sur le projecteur, lisible du fond de la salle.
- [ ] iPhone caméra sur pied, corps entier dans le cadre, tapis en place, volume au maximum (ou petite enceinte Bluetooth).
- [ ] Vidéos du plan B ouvertes, mode Replay testé.
- [ ] **Reset** après chaque répétition.

**Répétitions :** 3 au moins, dans la salle si possible, chronométrées. La meilleure est enregistrée (écran partagé : pièce filmée par un second téléphone + console) : c'est la vidéo de 2 minutes et le plan B.

---

## 10. Livrables

- **Repo** : branche `project2`, `project2/README.md` (une page, anglais, pour un data scientist : ce que fait le système, architecture, comment le lancer, résultats, limites). Tout se relance avec des commandes documentées.
- **Slides** (5 à 10, anglais, pour l'opérateur de téléassistance) : le problème → la solution (schéma du flux d'alerte) → pourquoi un agent et où sont les garde-fous → résultats (§7) → vie privée (tout en local, 3 variantes d'images) → impact (B23) → recommandation (pilote) et limites. Le 4e membre fait le premier jet, les trois relisent leurs chiffres.
- **Vidéo de 2 minutes** : la meilleure répétition (§9).

**Ce qu'on ne doit PAS dire :** que le système appelle de vrais secours (c'est une ligne de démo jouée par un coéquipier) ; que l'agent « comprend » la situation médicale ; un taux de fausses alertes en vie réelle ; que c'est prêt pour un déploiement ; un chiffre qui ne vient pas de `project2/results/`.
