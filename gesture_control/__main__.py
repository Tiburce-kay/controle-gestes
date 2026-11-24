"""Point d'entrée : ``python -m gesture_control`` ou ``controle-gestes``."""

import argparse
import sys
from pathlib import Path

from . import config


def build_parser():
    parser = argparse.ArgumentParser(
        prog="controle-gestes",
        description=f"Contrôle du PC par gestes de la main, via la webcam (v{config.VERSION}).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Table des gestes :\n" + config.gesture_table(),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {config.VERSION}")
    parser.add_argument("--camera", type=int, default=None, help="indice de la webcam (défaut : 0)")
    parser.add_argument("--config", metavar="FICHIER",
                        help=f"fichier de configuration TOML (défaut : {config.CONFIG_PATH} s'il existe)")
    parser.add_argument("--no-log", action="store_true", help="ne pas écrire de journal de session")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true",
                      help="observer les probabilités des doigts sans piloter le PC")
    mode.add_argument("--diagnostic", action="store_true",
                      help="vérifier l'installation (webcam, souris, zoom...) et quitter")
    mode.add_argument("--gestures", action="store_true", help="afficher la table des gestes et quitter")
    mode.add_argument("--print-config", action="store_true",
                      help="afficher un fichier de configuration d'exemple et quitter")
    mode.add_argument("--test-images", nargs="+", metavar="IMAGE",
                      help="classer des images fixes (geste attendu déduit du nom de fichier)")
    mode.add_argument("--replay", metavar="VIDEO", help="faire tourner le pipeline sur une vidéo, à sec")
    mode.add_argument("--stats", nargs="+", metavar="JOURNAL",
                      help="statistiques d'une ou plusieurs sessions (fichiers .jsonl)")
    return parser


def load_configuration(path_arg):
    """Charge --config, sinon le fichier par défaut s'il existe."""
    path = Path(path_arg) if path_arg else (config.CONFIG_PATH if config.CONFIG_PATH.exists() else None)
    if path is None:
        return None
    try:
        changed = config.load_file(path)
    except config.ConfigError as exc:
        raise SystemExit(f"Configuration : {exc}") from exc
    print(f"Configuration chargée : {path} ({len(changed)} réglage(s) modifié(s))")
    return path


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg_path = load_configuration(args.config)

    if args.diagnostic:
        from .doctor import run_diagnostic
        return run_diagnostic()
    if args.gestures:
        print(f"Contrôle par gestes v{config.VERSION}\n{config.gesture_table()}")
        return 0
    if args.print_config:
        print(config.dump_defaults(), end="")
        return 0
    if args.stats:
        from .testbench import analyze_log, print_stats
        status = 0
        for i, p in enumerate(args.stats):
            if not Path(p).exists():
                print(f"Journal introuvable : {p}", file=sys.stderr)
                status = 2
                continue
            if i:
                print()
            print_stats(analyze_log(p))
        return status

    # Les modes suivants chargent MediaPipe / OpenCV (imports plus lents).
    import cv2

    from .session_log import SessionLog

    cv2.setNumThreads(1)  # OpenCV en un thread : place au modèle de détection
    extra = {"config_file": str(cfg_path)} if cfg_path else None

    if args.test_images:
        from .testbench import run_test_images
        log = SessionLog("test", extra, enabled=not args.no_log)
        try:
            return run_test_images(args.test_images, log)
        finally:
            log.close()
            if log.path:
                print(f"Journal : {log.path}")

    if args.replay:
        from .testbench import run_replay
        if not Path(args.replay).exists():
            print(f"Vidéo introuvable : {args.replay}", file=sys.stderr)
            return 2
        log = SessionLog("replay", extra, enabled=not args.no_log)
        try:
            return run_replay(args.replay, log)
        except Exception as exc:
            log.error("main", exc)
            raise
        finally:
            log.close()
            if log.path:
                print(f"Journal : {log.path}")

    from .app import acquire_single_instance, run_live
    from .detector import ensure_model

    ensure_model()
    kind = "calibration" if args.calibrate else "live"
    log = SessionLog(kind, extra, enabled=not args.no_log)
    try:
        _lock = acquire_single_instance()  # gardé vivant jusqu'à la fin de la session
        camera = args.camera if args.camera is not None else config.CAMERA_INDEX
        run_live(camera, log, calibrate=args.calibrate)
        return 0
    except Exception as exc:
        log.error("main", exc)
        raise
    finally:
        log.close()
        if log.path:
            print(f"Journal : {log.path}")


if __name__ == "__main__":
    sys.exit(main())
