"""Compatibilité de l'ancienne commande de vérification navigateur."""
import argparse
from scripts.browser_v5 import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--executable")
    args = parser.parse_args()
    main(args.url, args.executable)
