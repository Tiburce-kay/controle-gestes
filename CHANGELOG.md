# Historique

## 5.0 — refonte

### Architecture
- Fichier unique de 1 478 lignes découpé en 16 modules à responsabilité unique.
- Paquet Python installable (`pip install -e .`) avec la commande `controle-gestes`.
- Dépendances figées sur les versions validées en usage réel.
- Données dans les emplacements standards (`~/.local/share/controle-gestes/`) au lieu du
  dossier du script.
- 69 tests automatisés, exécutés par GitHub Actions.

### Nouvelles fonctionnalités
- **Configuration TOML** : tous les réglages et la correspondance geste → action, avec
  validation et messages d'erreur précis (`--config`, `--print-config`).
- **Actions remappables** : n'importe quel geste peut déclencher clic, double-clic, clic droit,
  **clic milieu** (nouveau), zoom, défilement, ou rien.
- **Mode calibration** (`--calibrate`) : probabilité de chaque doigt et score de chaque geste en
  direct, sans piloter le PC.
- **Diagnostic** (`--diagnostic`) : vérifie webcam, souris virtuelle, loupe, modèle, et donne la
  commande de correction.
- **Analyse de sessions** (`--stats`) : temps par geste, actions, fps et latence d'une session.
- Raccourcis dans la fenêtre : `h` aide à l'écran, `p` pause ; fermer la fenêtre quitte proprement.
- Défilement inversable (`SCROLL_INVERT`), miroir désactivable (`MIRROR`).
- La loupe est remise dans son état d'origine à la sortie.

### Corrections
- **Zoom** : la v4 écrivait dans des clés GNOME inexistantes (`magnification-factor`,
  `mouse-tracking-mode` au lieu de `mag-factor`, `mouse-tracking`). Les erreurs étant masquées,
  le niveau de zoom ne changeait jamais : le geste ne faisait qu'allumer la loupe à son facteur
  par défaut. Le zoom progressif fonctionne désormais.
- **Position des repères** : lors d'une détection sur image réduite, la v4 multipliait les
  coordonnées normalisées par l'échelle, ce qui décalait la main vers le coin haut-gauche. La
  classification n'était pas affectée (elle est invariante à l'échelle) ; l'effet touchait la
  position du curseur, le lissage des repères et le défilement, à chaque réacquisition de la
  main — un cas rare en pratique (0,3 % des positions de curseur dans les journaux réels).
- **Hors GNOME** : l'absence de `gsettings` faisait planter le thread de vision au premier
  geste de zoom ; le zoom est désormais simplement désactivé, avec un message.
- **Modèle** : téléchargement atomique (plus de modèle corrompu après une coupure réseau).

## 4.0
- Extension des doigts par angles d'articulation, classificateur à gabarits avec scores,
  lissage temporel avec hystérésis, détection multi-échelles avec éclaircissement, curseur
  One-Euro découplé dans un thread, journalisation JSONL, banc de test et rejeu vidéo.
