#!/bin/sh
# Lance le contrôle par gestes avec l'environnement du projet.
# Sous Wayland, la souris virtuelle exige le groupe « input » :
#   - la session l'a déjà            -> lancement direct ;
#   - groupe ajouté depuis la connexion -> on l'acquiert à la volée avec `sg`
#     (aucune déconnexion nécessaire).
# Les arguments sont transmis tels quels (ex. : ./lancer.sh --calibrate).
DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$DIR/.venv/bin/controle-gestes"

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
