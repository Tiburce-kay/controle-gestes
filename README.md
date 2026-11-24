# Contrôle par gestes

> Piloter son ordinateur **uniquement avec la main**, devant une simple webcam :
> déplacer le curseur, cliquer, faire défiler, zoomer — sans souris ni clavier.

![tests](https://github.com/Tiburce-kay/controle-gestes/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7)
![Linux](https://img.shields.io/badge/Linux-Wayland%20%7C%20X11-FCC624?logo=linux&logoColor=black)
![Licence](https://img.shields.io/badge/licence-MIT-green)

Une webcam filme la main ; un modèle de vision (MediaPipe) en repère les 21 articulations ;
un classificateur maison reconnaît le geste et un moteur d'interprétation le traduit en
action système. Le projet vise un usage **réel et quotidien** : robustesse à la rotation de
la main et à l'éclairage, absence de clics accidentels, curseur fluide sans tremblement.
Il fonctionne sous **Wayland** (souris virtuelle par `uinput`), là où la plupart des outils
de ce type ne marchent que sous X11.

## Gestes

| Geste | Action par défaut |
|---|---|
| ☝️ Index seul levé | déplacer le curseur (et « armer » le zoom / le défilement) |
| 🖐️ Main ouverte | clic |
| ✌️ Index + majeur (V) | double-clic |
| 👍 Pouce seul sorti | clic droit |
| 🤟 3 doigts + mouvement vertical | défilement |
| 🤏 Pince (pouce + index collés) | zoom avant |
| 👌 Lettre F (pouce + index collés, 3 doigts tendus) | zoom arrière |
| ✊ Poing tenu 1 seconde | pause / reprise |

Toutes les actions sont **remappables** (voir [Configuration](#configuration)).
Dans la fenêtre : `h` affiche l'aide, `p` met en pause, `q` quitte.

**Sécurité d'usage.** Un clic exige que le geste soit tenu 0,3 s et ne se répète qu'après un
changement de geste (garder la main ouverte ne mitraille pas de clics). Le zoom et le
défilement exigent d'être « armés » au préalable par l'index seul, ce qui évite les zooms
accidentels. Après une pause, un court verrou ignore les gestes parasites.

## Installation

Prérequis : **Linux**, Python ≥ 3.11, une webcam.

```bash
git clone https://github.com/Tiburce-kay/controle-gestes.git
cd controle-gestes
python3 -m venv .venv
.venv/bin/pip install -e .            # session X11 : pip install -e ".[x11]"
.venv/bin/controle-gestes --diagnostic
```

Le diagnostic vérifie la webcam, l'accès à la souris virtuelle, la loupe, le modèle, et
**indique la commande exacte** pour corriger chaque problème. Le modèle de détection
(~8 Mo) est téléchargé au premier lancement.

### Wayland : accès à la souris virtuelle

Sous Wayland, l'application crée une souris virtuelle via `/dev/uinput`, qui doit être
accessible au groupe `input` :

```bash
sudo gpasswd -a $USER input
echo 'KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", GROUP="input", OPTIONS+="static_node=uinput"' \
  | sudo tee /etc/udev/rules.d/60-controle-gestes-uinput.rules
sudo udevadm control --reload && sudo modprobe uinput && sudo udevadm trigger --name-match=/dev/uinput
```

puis déconnexion / reconnexion. L'option `static_node=uinput` est indispensable :
`/dev/uinput` est créé au démarrage avant le chargement du module, et sans elle les droits
sont perdus à chaque redémarrage.

## Utilisation

```bash
./lancer.sh                 # contrôle en direct (gère le groupe input sans reconnexion)
./lancer.sh --camera 1      # autre webcam
./lancer.sh --calibrate     # observer les probabilités des doigts, sans piloter le PC
```

| Commande | Rôle |
|---|---|
| `controle-gestes` | contrôle en temps réel |
| `--calibrate` | mode calibration : barres de probabilité par doigt et score par geste, aucune action envoyée |
| `--diagnostic` | vérifie l'installation et propose les corrections |
| `--gestures` | affiche la table des gestes (selon la configuration courante) |
| `--test-images IMG…` | banc de test sur photos (geste attendu déduit du nom de fichier) |
| `--replay VIDEO` | rejoue tout le pipeline sur une vidéo, sans piloter le PC |
| `--stats JOURNAL…` | statistiques d'une session : temps par geste, actions, fps, latence |
| `--config FICHIER` | charge un fichier de configuration |
| `--print-config` | affiche un fichier de configuration d'exemple |

Un raccourci de bureau d'exemple est fourni : [`controle-gestes.desktop`](controle-gestes.desktop).

## Configuration

Tous les réglages (temporisations, seuils, zone active, vitesse de défilement…) et la
correspondance geste → action se règlent dans un fichier TOML, sans toucher au code :

```bash
controle-gestes --print-config > ~/.config/controle-gestes/config.toml
```

```toml
[reglages]
HOLD_TIME = 0.35          # tenir un geste un peu plus longtemps avant le clic
SCROLL_INVERT = true      # défilement « naturel »
MARGIN_X = 0.15           # zone active plus grande

[actions]
THUMB = "middle"          # pouce = clic milieu
OPEN = "none"             # désactiver la main ouverte
```

Actions disponibles : `click`, `double`, `right`, `middle`, `zoom+`, `zoom-`, `scroll`, `none`.
Un fichier invalide est refusé avec un message précis (réglage inconnu, mauvais type…).

## Analyse des sessions

Chaque session écrit un journal JSONL (`~/.local/share/controle-gestes/logs/`) : états,
actions, curseur, performances. `--stats` en extrait un bilan :

```
Durée        : 2749.6 s — main visible 18.6 % du temps
Performance  : 7.5 fps médian, inférence 89.2 ms médiane
Temps par geste :
  OPEN         235.0 s
  POINT        163.3 s
  FIST          62.3 s
Actions      : click=12, pause=10, resume=10, double=4, right=4
```

## Comment ça marche

```
webcam ─► HandDetector ─► 21 repères ─► finger_probs ─► classify ─► GestureRecognizer ─► GestureEngine ─► souris / loupe
          (MediaPipe,                   (angles des      (gabarits,   (lissage +           (armement, clics,
           suivi + recherche)            articulations)   scores)      hystérésis)          pause, scroll)
```

- **Doigts par angles d'articulation** : l'extension de chaque doigt est une probabilité
  calculée à partir des angles PIP/DIP et de rapports de distances — invariante à la
  rotation, à la distance et à la position de la main.
- **Classificateur à gabarits** : chaque geste est un gabarit de doigts tendus/repliés ;
  chaque frame produit un score de confiance par geste.
- **Stabilité temporelle** : scores lissés, hystérésis et confirmation sur deux frames
  éliminent le scintillement entre gestes proches (poing / pouce).
- **Curseur fluide** : filtre One-Euro (Casiez *et al.*, CHI 2012) puis rattrapage à la
  cadence de l'affichage, découplé de la cadence de détection (thread dédié).
- **Détection robuste** : suivi vidéo rapide, et recherche multi-échelles avec
  éclaircissement quand la main est perdue ou mal éclairée.

Détails : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Historique : [`CHANGELOG.md`](CHANGELOG.md).

## Tests

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

69 tests : géométrie, reconnaissance des 8 gestes sur des mains synthétiques (dont
l'invariance à l'échelle et à la rotation), moteur d'interprétation, configuration, filtre,
loupe, diagnostic, et un test de bout en bout sur de vraies photos. Ils tournent
automatiquement sur GitHub à chaque modification.

## Limites

- Une seule main à la fois ; un seul utilisateur devant la caméra.
- Le zoom repose sur la loupe d'accessibilité de **GNOME** ; ailleurs, les gestes de zoom
  sont ignorés (le reste fonctionne).
- Les performances dépendent du processeur : sur les sessions réelles les plus récentes
  (portable, CPU seul), l'analyse tourne entre 6 et 12 images/s, avec une inférence de
  80 à 110 ms. Le curseur reste fluide grâce à l'extrapolation entre deux mesures.
- Testé sous Linux uniquement.

## Auteur

Tiburce Fatchehoun — Licence en Administration des Réseaux Informatiques (ENEAM, Université
d'Abomey-Calavi). Licence MIT.
