"""Ménage prudent du projet : python scripts\\menage.py [--appliquer | --restaurer]

Sans option : SIMULATION. Rien n'est modifié, on affiche ce qui serait déplacé et pourquoi.
--appliquer : DÉPLACE (ne supprime JAMAIS) les candidats sûrs dans _a_supprimer\\, en gardant leur chemin d'origine.
--restaurer : remet tout à sa place d'origine (annule le ménage).
Un candidat n'est déplacé que si aucun fichier .py (src, scripts, tests) ni config.yaml ne le mentionne."""
import argparse
import csv
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
QUARANTAINE = RACINE / "_a_supprimer"
JOURNAL = QUARANTAINE / "menage_journal.csv"
# Seuls ces motifs sont examinés : tout le reste du projet est hors de portée du script.
CANDIDATS = ["src/**/pipeline.py", "src/**/run.py", "scripts/run.py", "run.py",
             "outputs/*partiel*", "outputs/probas_oos_ANCIEN_v1.csv"]
PROTEGES = ("sauvegarde", "probas_oos_filtrees", "probas_oos_K2", "journal_")     # jamais touchés, même si un motif les attrape


def textes_du_projet(exclus):
    """Texte de chaque .py (src, scripts, tests) et de config.yaml, sauf les fichiers exclus (le candidat, ce script)."""
    for dossier in ("src", "scripts", "tests"):
        for p in (RACINE / dossier).rglob("*.py"):
            if p.resolve() not in exclus and "_a_supprimer" not in p.parts:
                yield p, p.read_text(encoding="utf-8", errors="ignore")
    cfg = RACINE / "config.yaml"
    if cfg.exists():
        yield cfg, cfg.read_text(encoding="utf-8", errors="ignore")


def references(candidat: Path) -> list:
    """Fichiers qui mentionnent le candidat : import (pour un .py) ou simple apparition du nom de fichier."""
    exclus = {candidat.resolve(), Path(__file__).resolve()}
    nom, stem = candidat.name, candidat.stem
    r1 = re.compile(rf"(?m)^\s*from\s+[\w\.]*\b{re.escape(stem)}\b")                    # from msproj.pipeline import ...
    r2 = re.compile(rf"(?m)^\s*(?:from\s+\S+\s+)?import\s+[^#\n]*\b{re.escape(stem)}\b")  # import run / from msproj import run
    trouves = []
    for p, txt in textes_du_projet(exclus):
        if nom in txt or (candidat.suffix == ".py" and (r1.search(txt) or r2.search(txt))):
            trouves.append(p.relative_to(RACINE).as_posix())
    return trouves


def lister():
    vus, res = set(), []
    for motif in CANDIDATS:
        for p in sorted(RACINE.glob(motif)):
            if p.is_file() and p not in vus and "_a_supprimer" not in p.parts:
                vus.add(p)
                if any(m in p.name for m in PROTEGES):
                    res.append((p, False, ["fichier protégé"]))
                    continue
                refs = references(p)
                res.append((p, not refs, refs))
    return res


def appliquer(surs):
    QUARANTAINE.mkdir(exist_ok=True)
    nouveau = not JOURNAL.exists()
    with open(JOURNAL, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["date", "chemin_relatif"])
        for p in surs:
            rel = p.relative_to(RACINE)
            cible = QUARANTAINE / rel
            cible.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(cible))
            w.writerow([datetime.now().isoformat(timespec="seconds"), rel.as_posix()])
            print("Déplacé :", rel)
    (QUARANTAINE / "LISEZ_MOI.txt").write_text(
        "Fichiers mis de côté par scripts\\menage.py (rien n'a été supprimé).\n"
        "Pour tout remettre en place : python scripts\\menage.py --restaurer\n"
        "Ce dossier peut être supprimé à la main quand tout fonctionne.\n", encoding="utf-8")


def restaurer():
    if not JOURNAL.exists():
        sys.exit("Rien à restaurer : pas de journal de ménage.")
    with open(JOURNAL, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    for l in lignes:
        rel = Path(l["chemin_relatif"])
        src, dst = QUARANTAINE / rel, RACINE / rel
        if not src.exists():
            print("Absent de la quarantaine :", rel)
        elif dst.exists():
            print("Existe déjà, ignoré :", rel)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            print("Restauré :", rel)


ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group()
g.add_argument("--appliquer", action="store_true", help="déplace les candidats sûrs dans _a_supprimer")
g.add_argument("--restaurer", action="store_true", help="remet tout à sa place")
a = ap.parse_args()

if a.restaurer:
    restaurer()
    sys.exit()
res = lister()
if not res:
    print("Aucun candidat trouvé : il n'y a rien à nettoyer.")
    sys.exit()
for p, sur, refs in res:
    taille = p.stat().st_size / 1024
    verdict = "SÛR à déplacer" if sur else "GARDÉ (" + ", ".join(refs) + ")"
    print(f"{p.relative_to(RACINE).as_posix():55s} {taille:9.1f} Ko  {verdict}")
surs = [p for p, sur, _ in res if sur]
if a.appliquer:
    appliquer(surs)
    print(f"\n{len(surs)} fichier(s) déplacé(s) dans _a_supprimer. Pour annuler : python scripts\\menage.py --restaurer")
else:
    print(f"\nSIMULATION : {len(surs)} fichier(s) seraient déplacés. Rien n'a été modifié. Pour appliquer : --appliquer")