#!/bin/sh
# Lance le contrôle par gestes avec l'environnement du projet.
# Sous Wayland, la souris virtuelle exige le groupe « input » :
#   - la session l'a déjà            -> lancement direct ;
#   - groupe ajouté depuis la connexion -> on l'acquiert à la volée avec `sg`
#     (aucune déconnexion nécessaire).
# Les arguments sont transmis tels quels (ex. : ./lancer.sh --calibrate).
DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$DIR/.venv/bin/controle-gestes"

# Moins de bruit dans le terminal : polices système pour la fenêtre Qt d'OpenCV
# (le paquet n'en embarque pas) et journaux internes de MediaPipe limités.
for d in /usr/share/fonts/truetype/dejavu /usr/share/fonts/TTF /usr/share/fonts; do
    [ -d "$d" ] && export QT_QPA_FONTDIR="${QT_QPA_FONTDIR:-$d}" && break
done
export GLOG_minloglevel="${GLOG_minloglevel:-2}" TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"

if [ ! -x "$APP" ]; then
    echo "Environnement absent. Installez d'abord :"
    echo "  cd \"$DIR\" && python3 -m venv .venv && .venv/bin/pip install -e ."
    exit 1
fi

if [ "${XDG_SESSION_TYPE:-}" != "wayland" ] || id -Gn 2>/dev/null | grep -qw input; then
    exec "$APP" "$@"
fi
if getent group input | grep -qw "$(id -un)"; then
    exec sg input -c "\"$APP\" $*"
fi
echo "Sous Wayland, la souris virtuelle exige le groupe « input » :"
echo "  sudo gpasswd -a \$USER input   puis déconnexion / reconnexion."
exit 1
