"""Régénère le rapport PDF depuis les textes éditables et les résultats."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, PageBreak, Spacer, Table, TableStyle, Image

from src.preprocessing import DATA, LABELS, ROOT

DOCS, RESULTS = ROOT / "docs", ROOT / "results"
BLUE = colors.HexColor("#163957")
TEAL = colors.HexColor("#177285")
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("ReportSans", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("ReportSansBold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
STYLES = getSampleStyleSheet()
for name, size, lead, color in [
    ("Hero", 34, 39, BLUE), ("Section", 23, 28, BLUE), ("Body", 11, 16, BLUE),
    ("Small", 8, 12, BLUE), ("Kicker", 10, 14, TEAL),
]:
    STYLES.add(ParagraphStyle("R" + name, fontName="ReportSansBold" if name in {"Hero", "Section", "Kicker"} else "ReportSans",
                              fontSize=size, leading=lead, textColor=color, spaceAfter=12))


def para(value, style="Body"):
    return Paragraph(escape(str(value)), STYLES["R" + style])


def slide_table(frame, widths=None):
    grid = [[para(i, "Small") for i in frame.columns]]
    for row in frame.itertuples(index=False, name=None):
        grid.append([para(v, "Small") for v in row])
    table = Table(grid, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f5f8")]),
        ("LINEBELOW", (0, 0), (-1, 0), .6, TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    return table


def chart(path, width=454, max_height=350):
    if not path.exists():
        return para(f"Figure indisponible pour cette exécution : {path.stem}", "Small")
    image = Image(str(path))
    scale = min(width / image.imageWidth, max_height / image.imageHeight)
    image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
    return image


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=145)
    plt.close(fig)


def model_figures(name, temp):
    cm = pd.read_csv(RESULTS / f"confusion_{name}.csv", index_col=0)
    curves = pd.read_csv(RESULTS / f"curves_{name}.csv")
    norm = cm.div(cm.sum(axis=1), axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, data, fmt, title in zip(axes, [cm, norm], ["d", ".2f"], ["Effectifs", "Normalisée par classe réelle"]):
        values = data.to_numpy()
        ax.imshow(values, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, format(values[i, j], fmt), ha="center", va="center",
                        color="white" if values[i, j] > values.max() * .60 else "#163957")
        ax.set(xticks=range(3), xticklabels=LABELS, yticks=range(3), yticklabels=LABELS,
               xlabel="Classe prédite", ylabel="Classe réelle", title=title)
    first = temp / f"{name}_confusion.png"
    save(fig, first)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, kind, xlabel, ylabel in zip(axes, ["ROC", "PR", "Calibration"],
                                       ["Taux faux positifs", "Rappel", "Score moyen"],
                                       ["Taux vrais positifs", "Précision", "Fréquence observée"]):
        for label, data in curves[curves.curve.eq(kind)].groupby("class"):
            ax.plot(data.x, data.y, label=label, lw=1.6,
                    marker="." if kind == "Calibration" else None)
        if kind in {"ROC", "Calibration"}:
            ax.plot([0, 1], [0, 1], "--", color="#6f7e8c", lw=.7)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.03), xlabel=xlabel, ylabel=ylabel, title=kind)
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=7)
    second = temp / f"{name}_curves.png"
    save(fig, second)
    mask = pd.DataFrame(np.where(np.eye(3, dtype=bool), -1, cm.to_numpy()), index=cm.index, columns=cm.columns)
    err_row, err_col = np.unravel_index(mask.values.argmax(), mask.shape)
    error = f"L’erreur hors diagonale la plus fréquente est {mask.index[err_row]} → {mask.columns[err_col]} " \
            f"({mask.iloc[err_row, err_col]:,} lignes). La normalisation distingue cette fréquence de l’effet de la prévalence."
    calibration_count = int(curves.curve.eq("Calibration").sum())
    return first, second, error, calibration_count


def fmt(x):
    return f"{x:.3g}" if isinstance(x, (float, np.floating)) else x


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#ccd9e5"))
    canvas.line(49, 46, A4[0] - 49, 46)
    canvas.setFont("ReportSans", 8)
    canvas.setFillColor(BLUE)
    canvas.drawString(49, 32, "CREDITSCORE INTELLIGENCE · DATA MINING · 2026/2027")
    canvas.drawRightString(A4[0] - 49, 32, str(doc.page))


def build(temp):
    pages, figures, tables = [], [], []
    bench = pd.read_csv(RESULTS / "benchmark.csv").sort_values("cv_optimized", ascending=False)
    best = bench.iloc[0]
    metadata = json.loads((DATA.parent / "provenance.json").read_text(encoding="utf-8"))
    split = json.loads((RESULTS / "split.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((RESULTS / "diagnostics.json").read_text(encoding="utf-8")) if (RESULTS / "diagnostics.json").exists() else {}
    algorithms = json.loads((DOCS / "Modeles.json").read_text(encoding="utf-8"))
    methods = json.loads((DOCS / "Methodologie.json").read_text(encoding="utf-8"))

    def page(title, *elements):
        pages.append((title, list(elements)))

    def add_table(title, data, widths=None):
        tables.append((title, len(pages) + 4))
        return [slide_table(data, widths), Spacer(1, 8), para(title, "Small")]

    def add_figure(title, path, h=330):
        if path.exists():
            figures.append((title, len(pages) + 4))
        return [chart(path, max_height=h), Spacer(1, 8), para(title, "Small")]

    page("Résumé et Abstract", para(
        "Nous comparons des modèles classiques de classification du score de crédit sur un panel de "
        f"{metadata['panel_rows']:,} observations et {metadata['customers']:,} clients. Le protocole combine "
        "une séparation stricte des clients, cinq plis internes, un pipeline commun de traitement et un test final sans réglage."
    ), para(f"Le modèle sélectionné par validation est {best.model}, F1 macro CV {best.cv_optimized:.3f} et test "
            f"{best.f1_macro:.3f}. Le panel de la version finale est reconstruit depuis le train officiel Kaggle. "
            "L’expérience étudie la réplication d’une étiquette académique et ne valide aucun usage bancaire."),
        para("Abstract", "Kicker"), para(
        f"We benchmark {len(bench)} classical classifiers on a monthly credit score panel with held-out customers. "
        f"The model selected by grouped cross-validation is {best.model}, reaching a macro-F1 of {best.f1_macro:.3f} "
        "on the held-out customer set. The data were reconstructed from the official Kaggle training file. "
        "Results characterize label replication within this dataset and do not establish readiness for lending."
    ), para("Mots-clés / Keywords : credit score, grouped cross-validation, tabular classification, explainability."))
    for title, paragraphs in methods:
        visuals = []
        best_grid = RESULTS / f"search_{best.model}.csv"
        if title == "Apprentissage, optimisation et limites" and best_grid.exists():
            search = pd.read_csv(best_grid)
            fig, ax = plt.subplots(figsize=(7.8, 2.7))
            ax.errorbar(np.arange(1, len(search) + 1), search.mean_test_score, yerr=search.std_test_score,
                        fmt="o-", color="#177285", capsize=3)
            ax.set(xlabel="Configuration (ordre du CSV de recherche)", ylabel="F1 macro en CV",
                   xticks=np.arange(1, len(search) + 1))
            ax.grid(alpha=.18)
            path = temp / "grid.png"
            save(fig, path)
            visuals = add_figure(f"{best.model} : moyenne et écart-type par configuration", path, 150)
        page(title, *(para(t) for t in paragraphs), *visuals)

    target = pd.DataFrame({"Classe": LABELS,
                           "Apprentissage": [split["train_distribution"][x] for x in LABELS],
                           "Test": [split["test_distribution"][x] for x in LABELS]})
    page("Composition du panel et du test",
         para(f"Apprentissage : {split['train_rows']:,} lignes et {split['train_clients']:,} clients. "
              f"Test : {split['test_rows']:,} lignes et {split['test_clients']:,} clients. "
              f"La majorité Standard représente {split['test_distribution']['Standard']/split['test_rows']:.1%} du test."),
         *add_table("Répartition des classes entre partitions groupées", target, [130, 145, 145]),
         para(f"Source expérimentale : {metadata['source']}. Doublons exacts dans la copie d’entrée : "
              f"{metadata['input_exact_duplicates']}. Le groupe remappé sert à la validation, au bootstrap et au contrôle d’intégrité."))
    quality = pd.read_csv(RESULTS / "kaggle_quality.csv", index_col=0)
    highest = quality.semantic_missing_pct.sort_values(ascending=False)
    page("Qualité des colonnes",
         *add_figure("Taux de manquants avant et après contrôles sémantiques", ROOT / "assets/quality.png", 440),
         para(f"Le plus fort taux après contrôle est celui de {highest.index[0]} ({highest.iloc[0]:.2f} %). "
              "Cet écart résume la projection et les contrôles déterministes du train brut avant imputation."))
    desc = pd.read_csv(RESULTS / "descriptive.csv", index_col=0)
    compact = desc[["count", "mean", "std", "50%"]].map(fmt).reset_index(names="Variable")
    page("Profil numérique des clients", *add_table("Descriptifs des valeurs admissibles avant imputation", compact, [175, 67, 67, 67, 66]),
         para("Les écarts entre moyenne et médiane aident à repérer l’asymétrie. Les grandes dispersions de revenu et dette "
              "motivent une atténuation des extrêmes au sein de chaque pli."))
    page("Distributions conditionnelles",
         *add_figure("Dette, retard et utilisation du crédit par classe (valeurs sous le 99e centile)",
                     ROOT / "assets/class_boxplots.png"),
         para("La lecture combinée de la médiane et des quartiles permet de juger la séparation des classes. "
              "Le chevauchement empêche d’utiliser un seuil universel. Les observations mensuelles répétées peuvent donner "
              "plus de poids aux trajectoires complètes dans cette description."))
    if (ROOT / "assets/distributions.png").exists():
        page("Densité de la dette et modalités de paiement",
             *add_figure("Dette par classe et paiement du minimum dans l’apprentissage", ROOT / "assets/distributions.png"),
             para("Une KDE par classe compare la forme des distributions à aire égale. Le mélange des classes "
                  "n’est pas estimé par cette densité. La répartition du paiement du minimum est normalisée dans chaque classe, "
                  "afin que Standard ne domine pas le tracé par ses effectifs."))
    page("Structure des corrélations",
         *add_figure("Corrélations de rang de Spearman sur l’apprentissage", ROOT / "assets/correlation.png", 425),
         para("Les bandes de corrélations peuvent indiquer une redondance entre attributs financiers. La relation "
              "entre le revenu annuel et le salaire courant est plausible et réduit l’interprétabilité indépendante des deux."))
    stats = pd.read_csv(RESULTS / "statistics.csv")
    reduced = stats[["feature", "test", "statistic", "effect", "p_bh", "decision_fdr_05"]].map(fmt)
    reduced["p_bh"] = reduced["p_bh"].replace("0", "< 1e-300")
    page("Résultats des tests statistiques",
         *add_table("Coupe de janvier : statistique, effet, p ajustée et décision", reduced, [140, 75, 53, 47, 55, 90]),
         para("Un rejet indique une association détectable dans la coupe étudiée. La taille d’effet aide à comparer la force "
              "des associations au sein d’une même famille de tests. Le tableau CSV conserve aussi les effectifs, seuils attendus et p-values brutes."),
         para(f"Dans cette coupe, le retard obtient eta²_H={stats.loc[stats.feature.eq('Delay_from_due_date'), 'effect'].iloc[0]:.3f}, "
              f"alors que l’utilisation du crédit obtient {stats.loc[stats.feature.eq('Credit_Utilization_Ratio'), 'effect'].iloc[0]:.3f}. "
              "Un rejet pour ces deux variables ne signifie donc pas qu’elles séparent aussi bien les classes."))
    summary = bench[["model", "cv_initial", "cv_optimized", "f1_macro", "accuracy", "roc_auc_ovr", "log_loss"]].copy()
    summary.columns = ["Modèle", "CV init.", "CV opt.", "F1 test", "Accuracy", "AUC OvR", "Log-loss"]
    page("Comparaison principale",
         *add_table("Benchmark ordonné par validation croisée, métriques sur test", summary.map(fmt), [118, 52, 52, 52, 54, 60, 60]),
         para(f"{best.model} est le choix de cet essai sur validation. La comparaison du test porte sur un seul split. "
              "Les écarts faibles doivent être confrontés à la dispersion entre plis et aux compromis de calcul."),
         para(f"Le niveau du Zero-R est {bench.loc[bench.model.eq('Zero-R'), 'f1_macro'].iloc[0]:.3f} en F1 macro. "
              "Ses probabilités dégénérées expliquent la forte pénalité en log-loss."))
    for row in bench.itertuples(index=False):
        principles = algorithms[row.model]
        cm, curves, error, calibration_count = model_figures(row.model, temp)
        page(f"{row.model} · Ajustement et erreurs",
             *(para(t) for t in principles),
             para(f"CV initiale {row.cv_initial:.4f}, CV après recherche {row.cv_optimized:.4f}. "
                  f"F1 macro train {row.train_f1:.4f}, F1 macro test {row.f1_macro:.4f}. "
                  f"Écart train–test {row.train_f1-row.f1_macro:+.4f}. "
                  f"Recherche et ajustement {row.fit_seconds:.1f} s, prédiction test {row.predict_seconds:.2f} s."),
             *add_figure(f"{row.model} : confusion brute et normalisée", cm, 205), para(error))
        metrics = pd.DataFrame({
            "Métrique": ["Précision macro", "Rappel macro", "F1 pondéré", "Average precision macro", "Aire PR macro", "Log-loss", "Brier multiclasses", "MCC", "Kappa", "IC 95 % F1 macro"],
            "Valeur": [f"{getattr(row,x):.4f}" for x in ["precision_macro", "recall_macro", "f1_weighted",
                                                         "average_precision_macro", "pr_auc_macro", "log_loss", "brier_multiclass", "mcc", "kappa"]] +
                      [f"[{row.f1_ci_low:.4f}, {row.f1_ci_high:.4f}]"],
        })
        page(f"{row.model} · Discrimination et calibration",
             *add_figure(f"{row.model} : ROC, précision–rappel et calibration OvR", curves, 167),
             *add_table(f"{row.model} : métriques complémentaires et intervalle groupé", metrics, [260, 145]),
             para(f"Paramètres retenus : {row.parameters}"),
             para(f"Le tracé de calibration contient {calibration_count} bins non vides, classes réunies. "
                  "L’écart à la diagonale compare scores moyens et fréquences observées. Les courbes OvR traitent chaque classe séparément."))

    for slug, title, caption, text in [
        ("robustness", "Tests de résistance et ablations", "Scénarios expérimentaux et comparaison descriptive",
         "Les deux dernières lignes temporelles utilisent un modèle et un horizon différents de la référence. Leurs deltas ne sont pas des effets isolés de la dérive."),
        ("learning", "Sensibilité à la taille d’échantillon", "Validation interne sur sous-ensembles groupés emboîtés",
         "La fluctuation avec la fraction dépend de la composition des groupes. Le dernier point ne correspond pas au réajustement final sur tout le jeu d’apprentissage."),
        ("errors_Month", "Erreurs par mois", "Variation de la performance sur le test groupé",
         "Les mêmes clients réapparaissent à plusieurs mois. Les variations ne sont pas des comparaisons entre échantillons mensuels indépendants."),
        ("errors_age_group", "Analyse descriptive par tranche d’âge", "Rappel Poor et prévalence observée",
         "La prévalence et le rappel répondent à deux questions différentes. La mesure n’établit pas la conformité à un critère réglementaire d’équité."),
        ("permutation", "Importance par permutation", "Principaux attributs selon la baisse du F1 macro",
         "La dispersion reflète quatre répétitions de permutation. Les attributs peuvent être substituables. La permutation marginale ne conditionne pas sur les autres attributs."),
    ]:
        path = RESULTS / f"{slug}.csv"
        if path.exists():
            values = pd.read_csv(path)
            observation = []
            if slug == "robustness":
                missing = values[values.scenario.str.startswith("Masquage")].iloc[-1]
                proxy = values[values.scenario.eq("Ablation de Credit_Mix")].iloc[0]
                observation = [para(f"Au taux maximal de masquage testé, le F1 macro varie de {missing.delta:+.3f}. "
                                    f"Le retrait de Credit_Mix entraîne un écart de {proxy.delta:+.3f}.")]
            page(title, *add_table(caption, values.head(12).map(fmt)),
                 para(text), *observation, para(f"Diagnostics principaux : {diagnostics.get('model','voir tableau de résultats')}."))
    pdp_path = RESULTS / "pdp.csv"
    if pdp_path.exists():
        fig, ax = plt.subplots(figsize=(7.8, 3.1))
        for label, values in pd.read_csv(pdp_path).groupby("class"):
            ax.plot(values.debt, values.score, marker="o", label=label)
        ax.set(xlabel="Dette restante", ylabel="Score moyen")
        ax.legend()
        path = temp / "debt.png"
        save(fig, path)
        page("Dépendance partielle de la dette", *add_figure("Scores moyens sur la grille de dette", path),
             para("Les valeurs sont remplacées dans les profils de référence, puis les scores sont moyennés. "
                  "Le ratio dette / revenu est recalculé automatiquement. La courbe combine donc les effets directs et dérivés sur le modèle."))
    for slug, title, prose in [
        ("shap_summary", "Forêt : amplitude moyenne de SHAP", "La moyenne des contributions absolues décrit l’amplitude d’influence. Elle masque le sens des contributions."),
        ("shap_beeswarm", "Forêt : distribution des contributions", "Une colonne peut décaler le score à gauche ou à droite selon le profil et ses interactions. Les couleurs décrivent les entrées transformées."),
        ("shap_waterfall", "Forêt : explication d’un profil", "Le chemin cumule les contributions signées depuis l’espérance de référence. Une assertion vérifie la reconstruction du score Poor."),
    ]:
        path = ROOT / "assets" / f"{slug}.png"
        if path.exists():
            page(title, *add_figure(title, path, 410), para(prose),
                 para("TreeSHAP sur Random Forest, classe Poor, 120 lignes de test sélectionnées de manière reproductible."))
    original = pd.read_csv(RESULTS / "history/benchmark_v2.csv")[["model", "f1_macro"]]
    version = bench[["model", "f1_macro"]].merge(original, on="model", suffixes=("_v3", "_v2"))
    version["delta_test"] = version.f1_macro_v3 - version.f1_macro_v2
    page("Positionnement scientifique et mots-clés",
         para("Mots-clés : score de crédit, classification multiclasse, validation groupée, calibration, interprétabilité."),
         para("Le benchmark compare un modèle de prévalence, des distances, des frontières de marge et des ensembles "
              "d’arbres. Ces familles répondent différemment à la taille du panel, au déséquilibre et aux non-linéarités. "
              "Les méthodes de la bibliographie sont utilisées dans un cadre d’attribution de classe contemporaine."),
         para("En minimisation du risque probabiliste, la log-loss est la moyenne de −log p(y). Le Brier est la moyenne "
              "de la somme des carrés des écarts entre score et indicatrice. Pour trois classes, le Brier non divisé "
              "par le nombre de classes prend ses valeurs entre zéro et deux. F1 macro traduit une autre priorité, "
              "avec un poids égal par étiquette après décision."),
         para("Le test réutilisé ne permet pas de valider une amélioration externe. Les prédictions rejouées servent à "
              "contrôler la cohérence du benchmark et à rendre la comparaison auditée, sans nouveau réglage sur le test."))
    page("Comparer les versions sans confondre les effets",
         *add_table("F1 macro V2 et V3 sur clés client–mois alignées", version.map(fmt)),
         para("Le test a la même composition d’une édition à l’autre. La V3 a été conçue après l’audit de la V2. "
              "Il s’agit donc d’un test interne réutilisé, et une confirmation indépendante demande des données nouvelles."),
         para("La source, le prétraitement et le réglage changent simultanément. Les écarts ne séparent pas ces effets. "
              "La comparaison initial–optimisé sur des plis V3 identiques est plus ciblée, mais elle contient l’optimisme de sélection."))
    page("Hypothèses statistiques et choix des unités",
         para("Kruskal–Wallis agrège les rangs de plusieurs groupes indépendants. La statistique sans correction "
              "est 12/(N(N+1)) fois la somme des carrés des rangs totaux divisés par les effectifs, moins 3(N+1). "
              "Les ex æquo exigent de diviser par le facteur correspondant aux groupes de rangs égaux."),
         para("Pour le khi-deux, l’effectif attendu d’une case est le produit de ses marges divisé par N. "
              "Les résidus de Pearson décomposent la statistique et montrent le sens d’une surreprésentation. "
              "Le regroupement des modalités rares est une règle fixée avant le test."),
         para("Janvier évite de compter huit observations corrélées comme huit clients. Les tests restent "
              "des comparaisons marginales non ajustées, sensibles au manque et aux variables confondantes. "
              "La correction BH porte sur les cinq hypothèses de la famille, pas sur toutes les explorations des carnets."),
         para("Un résultat très significatif peut correspondre à un effet faible. Le V de Cramér et l’eta carré "
              "de rang ne mesurent pas la même propriété et ne sont pas interprétés sur une échelle commune."))
    opt = bench[["model", "candidates", "cv_initial_std", "cv_optimized_std", "refit_seconds"]].copy()
    opt.columns = ["Modèle", "Candidats", "σ initial", "σ après réglage", "Réajustement (s)"]
    page("Coût et incertitude de la recherche",
         *add_table("Candidats, dispersion population sur cinq plis et réajustement", opt.map(fmt)),
         para("Les estimations intra-CV sont corrélées par le partage de l’apprentissage entre plis. Le gain de sélection est descriptif. "
              "Le temps global inclut l’initial, la recherche, le réajustement et, pour SVM, le calcul hors pli. Le KNN utilise 3 000 clients "
              "pour comparer distances et voisinages, puis se réajuste sur 10 000 clients. Ses scores CV ont donc un support différent."))
    cal = pd.read_csv(RESULTS / "svm_calibration.csv")
    cal_curves = pd.read_csv(RESULTS / "svm_calibration_curves.csv")
    cal_curves = cal_curves.loc[cal_curves.curve.eq("Calibration")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
    for ax, label in zip(axes, LABELS):
        ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
        for method, values in cal_curves.loc[cal_curves["class"].eq(label)].groupby("method"):
            ax.plot(values.x, values.y, "o-", label=method)
        ax.set_title(label)
        ax.set_xlabel("Probabilité moyenne")
    axes[0].set_ylabel("Fréquence observée")
    axes[-1].legend(fontsize=6, loc="upper left")
    calibration_fig = temp / "svm_calibration.png"
    save(fig, calibration_fig)
    page("Calibration probabiliste groupée",
         *add_table("Entropie croisée et Brier sur clients de test", cal.map(fmt)),
         *add_figure("Fiabilité par classe et méthode de calibration", calibration_fig, 190),
         para("On note s(x) le vecteur de trois marges. La carte apprise est p(x) = softmax(W s(x) + b). "
              "Chaque marge d’apprentissage provient d’un pipeline ajusté sans le client correspondant, ce qui évite la réutilisation du même profil."),
         para("La recherche choisit les hyperparamètres avant ce recalcul sur le train. Les plis de calibration ne constituent donc pas un test entièrement indépendant. "
              "L’évaluation rapportée utilise 2 500 clients de test exclus de l’ensemble des ajustements."),
         para("Brier multiclasse : moyenne de la somme des carrés des écarts entre probabilités et vecteur indicateur. "
              "La log-loss pénalise les erreurs confiantes. Une amélioration de calibration n’implique pas une amélioration du F1."))
    exact = pd.read_csv(RESULTS / "svm_exact_study.csv")
    page("Noyaux exacts et représentation Nyström",
         *add_table("Comparaison à 700 clients pour l’ajustement final", exact[["family","kernel","cv","cv_std","test_f1","median_fit_seconds"]].map(fmt)),
         para("Le SVC compare les noyaux linéaire, RBF et polynomial avec cinq plis groupés, sur les mêmes 5 600 lignes internes que le comparateur. "
              "Le noyau RBF vaut exp(−γ ||x−z||²). La recherche du noyau polynomial compare les degrés deux et trois. L’approximation réduit la taille de la représentation, au prix d’une erreur d’approximation."),
         para("Libsvm et LinearSVC ont aussi des différences de perte et d’extension multiclasse. Le contraste ne peut pas être attribué uniquement à Nyström. "
              "Les modèles exacts à 80 000 lignes restent hors de l’expérience, compte tenu du coût des noyaux."))
    page("Bilan et perspectives", para(
        f"Ce protocole attribue un F1 macro de {best.f1_macro:.3f} au modèle choisi par CV. "
        "La portée est limitée au panel disponible et à la classification contemporaine. "
        "Les trajectoires changent d’un client à l’autre et la provenance de certains attributs reste imparfaite."
    ), para(
        "Les prolongements scientifiques les plus utiles sont de répéter le protocole en repartant du brut, "
        "de vérifier la date de disponibilité des variables, de définir un véritable horizon futur et de mesurer la calibration "
        "sur un nouvel ensemble. Une comparaison multi-splits groupée documenterait la variabilité du classement."
    ), para("Les annexes du projet incluent le dictionnaire complet, l’audit historique, la matrice de conformité et la Model Card."))
    page("Annexe de reproduction et usage de Streamlit",
         para("Le mode immédiat charge les panels préparés, le benchmark et les estimateurs locaux. Le tableau EDA "
              "combine statistiques, valeurs manquantes, distributions, catégories, corrélations et filtres. "
              "Le formulaire en ligne et l’import de lot appliquent les pipelines sauvegardés."),
         para("Le mode scientifique s’exécute dans un nouveau répertoire. Il prépare le panel si demandé, ajuste les "
              "modèles sur les partitions groupées et ne publie la copie qu’après les tests. Les artefacts livrés "
              "comprennent les prédictions de test par indice local et les empreintes SHA-256."),
         para("La table de conformité associe chaque exigence au code, aux résultats ou à la validation qui la documente. "
              "Les contributions individuelles nécessitent les preuves authentiques du dépôt. Les annexes éditables "
              "incluent la provenance, le dictionnaire, le guide de publication et les sources des notebooks."))
    screenshots = DOCS / "screenshots"
    if (screenshots / "01_executive_dashboard.png").is_file():
        page("Interface V5 · Tableau de bord",
             *add_figure("Capture Chromium du tableau de bord sur le panel livré",
                         screenshots / "01_executive_dashboard.png", 325),
             para("Les métriques sont chargées depuis les résultats locaux. La sélection de modèle repose sur la validation croisée. Les raccourcis ouvrent les pages de prédiction, d’exploration, de comparaison et de documentation."))
    if (screenshots / "02_credit_prediction.png").is_file():
        page("Interface V5 · Prédiction et export",
             *add_figure("Capture Chromium du formulaire et des résultats",
                         screenshots / "02_credit_prediction.png", 325),
             para("La jauge représente la plus grande probabilité de classe fournie par le modèle. Le formulaire et le lot CSV emploient les pipelines sauvegardés. Le profil d’exemple est une combinaison de statistiques et les sensibilités n’établissent pas de causalité."))
    refs = (DOCS / "References.md").read_text(encoding="utf-8").splitlines()
    page("Bibliographie", *(para(line[2:], "Small") for line in refs if line.startswith("- ")))

    cover = [Spacer(1, 125), para("FOUILLE DE DONNÉES · MINI-PROJET", "Kicker"),
             para("CreditScore<br/>Intelligence V5".replace("<br/>", " "), "Hero"),
             para("Classification multiclasses de scores de crédit sur un panel client–mois", "Section"),
             Spacer(1, 48), para("RSD10 · RSD12 · SIAD21 · SIAD23"), para("Année académique 2026/2027")]
    body = list(cover)
    body.extend([PageBreak(), para("Table des matières", "Section")])
    midpoint = (len(pages) + 1) // 2
    halves = [list(range(midpoint)), list(range(midpoint, len(pages)))]
    n = max(map(len, halves))
    rows = []
    for k in range(n):
        entry = []
        for column in halves:
            if k < len(column):
                i = column[k]
                entry.append(f"{i+4:02d}  {pages[i][0]}")
            else:
                entry.append("")
        rows.append(entry)
    contents = Table([[para(v, "Small") for v in row] for row in rows], colWidths=[244, 244])
    contents.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 0),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), -5),
                                  ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    body.extend([contents, PageBreak(), para("Liste des figures et tableaux", "Section")])
    index = [f"F{i} · p. {page_no} · {title}" for i, (title, page_no) in enumerate(figures, 1)]
    index += [f"T{i} · p. {page_no} · {title}" for i, (title, page_no) in enumerate(tables, 1)]
    if len(index) % 2:
        index.append("")
    entries = [[para(v, "Small") for v in index[i:i+2]] for i in range(0, len(index), 2)]
    overview = Table(entries, colWidths=[244, 244])
    overview.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 0),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), -5),
                                  ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    body.append(overview)
    for title, elements in pages:
        body.extend([PageBreak(), para(title, "Section"), *elements])
    doc = SimpleDocTemplate(str(DOCS / "Rapport_MiniProject.pdf"), pagesize=A4, title="CreditScore Intelligence V5",
                            author="RSD10 · RSD12 · SIAD21 · SIAD23", leftMargin=47, rightMargin=47,
                            topMargin=48, bottomMargin=57)
    doc.build(body, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        build(Path(work))
