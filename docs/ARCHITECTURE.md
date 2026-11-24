# Architecture

## Vue d'ensemble

Deux threads :

- le **thread de vision** (`worker.py`) capture, détecte, reconnaît et déclenche les actions
  ponctuelles (clics, défilement, zoom). L'inférence coûte ~80 à 110 ms sur un CPU de portable ;
- le **thread principal** (`app.py`) affiche la fenêtre et déplace le curseur à la cadence de
  l'affichage, vers la dernière cible publiée par le thread de vision.

Ce découplage rend le curseur fluide même quand la détection ne tourne qu'à 6-12 images/s.

```
                        thread de vision                                  thread principal
webcam ─► HandDetector ─► finger_probs ─► classify ─► GestureRecognizer ─► GestureEngine
             │                                                               │
             └──► cible du curseur (One-Euro) ─────────────────────────────► rattrapage + extrapolation ─► souris
                                                                             dispatch ─► souris / loupe
```

## Modules

| Module | Rôle |
|---|---|
| `config.py` | réglages, correspondance geste → action, chargement/validation du fichier TOML |
| `geometry.py` | distances, angles, taille et centre de la main |
| `fingers.py` | probabilité d'extension de chaque doigt |
| `classifier.py` | gabarits de gestes → score de confiance par geste |
| `recognizer.py` | lissage temporel et hystérésis → geste courant stable |
| `engine.py` | sémantique : armement, clics, actions continues, pause |
| `filters.py` | filtre One-Euro |
| `detector.py` | MediaPipe Hand Landmarker : suivi + recherche multi-échelles |
| `worker.py` | thread de vision, annotations de la fenêtre, mode calibration |
| `app.py` | boucle principale, curseur, raccourcis clavier, instance unique |
| `mouse.py` | souris : `uinput` (Wayland), `pyautogui` (X11), nulle (calibration) |
| `magnifier.py` | loupe GNOME via `gsettings`, repli sans GNOME, restauration à la sortie |
| `screen.py` | résolution d'écran (DBus Mutter, puis DRM) |
| `session_log.py` | journal JSONL de session |
| `testbench.py` | banc de test sur images, rejeu vidéo, analyse de journaux |
| `doctor.py` | diagnostic de l'installation |

Les modules de logique (`geometry` → `engine`) ne dépendent ni de la caméra, ni de l'écran, ni
de MediaPipe : ils sont testés de façon déterministe sur des mains synthétiques.

## Reconnaissance

### Extension des doigts

Pour l'index, le majeur, l'annulaire et l'auriculaire, la probabilité d'extension combine :

- l'angle à l'articulation PIP (≈ 175° doigt tendu, < 100° replié) — poids 0,50 ;
- l'angle à l'articulation DIP — poids 0,15 ;
- le rapport distance(pointe, poignet) / distance(PIP, poignet) (≈ 1,25 tendu, ≈ 0,85 replié) — poids 0,35.

Le pouce, plus difficile, combine son écartement par rapport à l'auriculaire, au centre de la
paume et surtout à la pointe de l'index (collé dessus dans un poing), ainsi que deux angles.

Toutes ces grandeurs sont des angles ou des rapports de distances : le résultat ne dépend ni
de la distance à la caméra, ni de la position, ni de l'inclinaison de la main (vérifié par les tests).

### Gestes

Chaque geste est un gabarit (pouce, index, majeur, annulaire, auriculaire) de 1 (tendu) et
0 (replié). Le score est l'accord pondéré entre les probabilités et le gabarit ; le pouce, plus
bruité, pèse 0,75. Deux garde-fous évitent la confusion poing / pouce. La pince et le F se
définissent par le contact pouce-index, plus l'état des autres doigts.

### Stabilité

`GestureRecognizer` lisse les scores (moyenne exponentielle), exige une avance nette
(`SWITCH_MARGIN`) et deux frames consécutives pour changer de geste. La disparition de la main
est prise en compte immédiatement.

### Interprétation

`GestureEngine` applique trois familles d'actions :

- **ponctuelles** (clics) : déclenchées après `HOLD_TIME`, une seule fois par entrée dans le geste ;
- **continues** (zoom, défilement) : exigent un armement préalable par l'index seul, puis restent
  actives tant que le geste est tenu ; le défilement est limité en débit ;
- **bascule** : le poing tenu `PAUSE_HOLD` met en pause ou reprend, avec tolérance au scintillement.

La famille d'un geste dépend de l'action qui lui est associée dans `config.ACTIONS` : remapper
un geste change automatiquement son comportement.

## Curseur

La cible est la base de l'index, projetée de la zone active (marges de 20 %) vers l'écran, puis
filtrée par **One-Euro** : lissage fort à l'arrêt (plus de tremblement), faible en mouvement
rapide (pas de latence perçue). Le thread principal extrapole la vitesse filtrée entre deux
mesures (amortie sur 0,16 s) puis rattrape la cible avec une constante de temps de 0,1 s.

## Détection

`HandDetector` fonctionne en deux étages :

1. **suivi vidéo** (mode VIDEO de MediaPipe) : une main déjà vue est suivie d'une image à
   l'autre sans redétecter la paume — le chemin rapide ;
2. **recherche** (mode IMAGE) : à l'acquisition ou quand le suivi échoue, essai de plusieurs
   échelles puis d'une version éclaircie (gamma), pour les mains mal éclairées. La variante qui
   réussit est mémorisée ; la recherche est espacée pour préserver le processeur.

## Validation de la refonte (v4 → v5)

Le passage d'un fichier unique de 1 478 lignes à 16 modules a été contrôlé par :

- **équivalence numérique** de la classification sur photos réelles (scores identiques au millionième) ;
- **équivalence de comportement** du moteur et de la reconnaissance : 20 000 frames de gestes
  aléatoires pour le moteur et 10 000 pour la reconnaissance, rejouées dans l'ancienne et la
  nouvelle version, sans aucun écart de sortie ni d'état interne ;
- des tests unitaires et de bout en bout (voir `tests/`).
