# Génération de spectres de transpondeur satellite

Ce dépôt contient la première brique du projet : un script Python qui génère
des **vues simulées de spectres moyennés de transpondeur**, avec la vérité
terrain des intervalles de fréquence occupés par chaque porteuse.

La cible finale est un réseau de neurones (par exemple un U-Net 1D) qui, à
partir de la PSD moyennée, produit un masque ou des intervalles de fréquences
où se trouve une porteuse unique.

## Aperçu visuel

![Aperçu de spectres simulés](docs/spectrum_overview.png)

*Grille de 12 vues du dataset `simulated_spectra/`. Les zones orange
correspondent aux supports de porteuses de vérité terrain.*

![Exemple de spectre](docs/sample_spectrum_000000.png)

## Fichiers

- `simulate_transponder.py` : générateur et CLI.
- `plot_spectra.py` : génération de vues PNG depuis un dataset existant.
- `unet1d.py` : U-Net 1D, loss BCE + Dice et post-traitement des masques.
- `train_unet.py` : entraînement, validation, test et sauvegarde des prédictions.
- `evaluate_unet.py` : évaluation sur de nouveaux spectres et calcul du taux de
  succès.
- `detect_carriers.py` : détection sur un spectre unique ou une acquisition IQ
  et écriture de `carriers.json`.
- `acquisition_io.py` : lecture des descripteurs `acquisition.json`, des
  fichiers IQ et calcul de la PSD moyennée.
- `gui_detect.py` : GUI tkinter de chargement d'une acquisition, affichage du
  spectre et des porteuses détectées.
- `simulated_case.py` : génération à la demande d'un cas simulé homogène aux
  jeux d'entraînement, avec sa vérité terrain.
- `carriers_io.py` : construction du `carriers.json` compatible avec le projet
  `RF_transpondeur_characterization_with_DVB_analysis`.
- `noise_floor.py` : estimateur annexe du plancher de bruit (réseau 1D,
  cibles, loss, métriques, inférence).
- `train_noise_floor.py` : entraînement de l'estimateur de plancher de bruit.
- `estimate_noise_floor.py` : estimation du plancher sur un spectre `.npz` ou
  une acquisition IQ, avec export JSON et figure.
- `tests/test_noise_floor.py` : tests de l'estimateur, de son entraînement et
  de son intégration à `carriers.json`.
- `tests/test_simulate_transponder.py` : tests de géométrie, labels, SRRC et
  reproductibilité.
- `tests/test_plot_spectra.py` : test du rendu PNG.
- `tests/test_train_unet.py` : tests du réseau, du découpage et de
  l'entraînement de bout en bout.
- `tests/test_evaluate_unet.py` : tests de l'appariement d'intervalles et de
  l'évaluation de bout en bout.
- `tests/test_carriers_io.py` : tests du schéma `carriers.json`.
- `tests/test_acquisition_io.py` : tests des descripteurs IQ, des formats
  `int16_le`/`float32_le` et du calcul de PSD.
- `requirements.txt` : dépendances de simulation et de tracé.
- `requirements-train.txt` : dépendances supplémentaires pour l'entraînement.
- `docs/spectrum_overview.png` : aperçu de 12 vues simulées.
- `docs/sample_spectrum_000000.png` : exemple de vue individuelle.
- `docs/unet_training_curves.png` : courbes de loss et de Dice d'un run.
- `docs/unet_prediction_example.png` : exemple de prédiction du U-Net.
- `docs/unet_eval_failure_example.png` : exemple de vue en échec (intervalles
  fusionnés).
- `docs/gui_detect.png` : capture de la GUI de détection sur une acquisition.
- `docs/gui_detect_test5.png` : capture sur l'acquisition réelle `test5.json`,
  après suppression des flancs de filtre.
- `docs/edge_taper.png` : comparaison de la transition de canal aux bords du
  transpondeur, avec et sans lissage.
- `docs/noise_floor_example.png` : plancher de bruit vrai et estimé sur une vue
  simulée.
- `docs/noise_floor_20_cases.png` : 20 cas représentatifs de planchers de
  bruit simulés, avec modulation lente de l'ondulation.
- `docs/noise_floor_training_curves.png` : courbes d'entraînement de
  l'estimateur de plancher.
- `docs/noise_floor_test5.png` : plancher estimé sur l'acquisition réelle
  `test5.json`.
- `docs/gui_detect_noise_floor.png` : GUI avec plancher de bruit par bin.
- `docs/gui_detect_simulated.png` : GUI sur un cas simulé à la demande, avec
  vérité terrain et comparaison des détections.
- `README.md` : ce document.

## Installation

Un environnement virtuel `.venv` est déjà présent dans le répertoire. Pour
l'activer :

```bash
source .venv/bin/activate
```

Pour le recréer ou l'installer sur une autre machine :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`matplotlib` n'est nécessaire que pour l'option `--plots`.

## Utilisation rapide

```bash
# 100 vues, 3 figures de contrôle
python3 simulate_transponder.py \
    --n-samples 100 \
    --output-dir data/simulated \
    --seed 42 \
    --plots 3
```

Aide complète :

```bash
python3 simulate_transponder.py --help
```

Exemple avec les paramètres du cahier des charges :

```bash
python3 simulate_transponder.py \
    --sample-rate-mhz 80 \
    --bandwidth-mhz 72 \
    --n-carriers-min 10 \
    --n-carriers-max 50 \
    --symbol-rate-min-kbaud 100 \
    --symbol-rate-max-mbaud 40 \
    --snr-min-db 1 \
    --snr-max-db 20 \
    --avg-min 16 \
    --avg-max 256 \
    --ripple-max-db 5 \
    --ripple-cycles-max 5 \
    --n-samples 1000
```

## Aperçu PNG d'un dataset existant

Le script `plot_spectra.py` relit un dataset déjà généré et crée une vue
d'ensemble en grille :

```bash
python plot_spectra.py --dataset-dir simulated_spectra
```

Sortie :

```text
simulated_spectra/plots/overview.png
```

Pour ajouter quelques PNG individuels :

```bash
python plot_spectra.py --dataset-dir simulated_spectra --individual 5
```

Pour générer un PNG pour toutes les vues :

```bash
python plot_spectra.py --dataset-dir simulated_spectra --all
```

Le dataset actuellement présent dans `simulated_spectra/` possède déjà :

- `simulated_spectra/plots/overview.png` : grille de 12 vues ;
- `simulated_spectra/plots/sample_000000.png` à
  `sample_000099.png` : une vue PNG pour chacune des 100 vues.

## Entraînement du U-Net 1D

### Installation des dépendances

```bash
python -m pip install -r requirements-train.txt
```

Vérification du GPU :

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Avec une RTX A4000 laptop (8 Go), les tailles par défaut passent sans
difficulté : le modèle de base (32 canaux, profondeur 5) compte environ
10,5 M paramètres et tient largement en mémoire vidéo avec un batch de 8.

### Lancement

```bash
python train_unet.py \
    --data-dir simulated_spectra \
    --output-dir runs/unet \
    --epochs 100 \
    --batch-size 8 \
    --amp
```

Pour améliorer la séparation des porteuses accolées, le levier le plus
efficace est d'augmenter fortement le nombre de vues et de pondérer les bins
de gap dans la loss :

```bash
python simulate_transponder.py \
    --n-samples 2000 \
    --output-dir data/simulated_2000 \
    --seed 7

python train_unet.py \
    --data-dir data/simulated_2000 \
    --output-dir runs/unet_2000 \
    --epochs 100 \
    --batch-size 16 \
    --gap-weight 10 \
    --amp
```

Pour ajouter des cas à faible nombre de porteuses, générer un second jeu et
le concaténer avec `--extra-data-dir` :

```bash
python simulate_transponder.py \
    --n-samples 500 \
    --output-dir data/simulated_low_500 \
    --seed 123 \
    --n-carriers-min 0 \
    --n-carriers-max 10

python train_unet.py \
    --data-dir data/simulated_2000 \
    --extra-data-dir data/simulated_low_500 \
    --output-dir runs/unet_2500 \
    --epochs 100 \
    --batch-size 16 \
    --gap-weight 10 \
    --amp
```

`--extra-data-dir` est répétable. Pour ajouter 1 000 cas de 0 à 50 porteuses
avec des rythmes symboles jusqu'à 60 Mbaud :

```bash
python simulate_transponder.py \
    --n-samples 1000 \
    --output-dir data/simulated_wide_1000 \
    --seed 999 \
    --n-carriers-min 0 \
    --n-carriers-max 50 \
    --symbol-rate-min-kbaud 100 \
    --symbol-rate-max-mbaud 60

python train_unet.py \
    --data-dir data/simulated_2000 \
    --extra-data-dir data/simulated_low_500 \
    --extra-data-dir data/simulated_wide_1000 \
    --output-dir runs/unet_3500 \
    --epochs 100 \
    --batch-size 16 \
    --gap-weight 10 \
    --amp
```

Pour ajouter 1 000 cas supplémentaires avec les bords de transpondeur lissés :

```bash
python simulate_transponder.py \
    --n-samples 1000 \
    --output-dir data/simulated_wide_smooth_1000 \
    --seed 1001 \
    --n-carriers-min 0 \
    --n-carriers-max 50 \
    --symbol-rate-min-kbaud 100 \
    --symbol-rate-max-mbaud 60

python train_unet.py \
    --data-dir data/simulated_2000 \
    --extra-data-dir data/simulated_low_500 \
    --extra-data-dir data/simulated_wide_1000 \
    --extra-data-dir data/simulated_wide_smooth_1000 \
    --output-dir runs/unet_4500 \
    --epochs 100 \
    --batch-size 16 \
    --gap-weight 10 \
    --amp
```

Le script :

1. charge les `.npz` du dataset ;
2. normalise les PSD avec la moyenne et l'écart-type du jeu d'entraînement ;
3. découpe les vues en `train` / `val` / `test` (10 % / 10 % par défaut,
   graine fixée) ;
4. entraîne le U-Net avec la loss `BCE + Dice`, un optimiseur AdamW, un
   scheduler cosinus, du mixed precision (`--amp`) et un early stopping ;
5. restaure le meilleur checkpoint selon le Dice de validation ;
6. règle automatiquement le seuil et le post-traitement (`min_interval_bins`,
   `max_hole_bins`) sur le jeu de validation, en maximisant le nombre de vues
   où toutes les porteuses sont séparées correctement ;
7. évalue le modèle sur le jeu de test, puis écrit les masques et intervalles
   prédits.

Options utiles :

| Option | Défaut | Rôle |
|---|---|---|
| `--data-dir` | `simulated_spectra` | Dataset principal |
| `--extra-data-dir` | aucun | Dataset supplémentaire concaténé, répétable (identifiants réindexés) |
| `--init-checkpoint` | aucun | Checkpoint de départ pour un affinage (poids, normalisation et architecture rechargés) |
| `--epochs` | `100` | Nombre maximal d'époques |
| `--batch-size` | `8` | Taille de batch |
| `--lr` | `1e-3` | Pas d'apprentissage initial |
| `--base-channels` | `32` | Canaux du premier niveau |
| `--depth` | `5` | Niveaux d'encodeur (`n_fft` doit être divisible par `2^depth`) |
| `--loss` | `bce_dice` | `bce`, `dice` ou `bce_dice` |
| `--threshold` | `0.5` | Seuil initial, réoptimisé sur la validation |
| `--min-interval-bins` | `3` | Largeur minimale d'un intervalle, réoptimisée |
| `--max-hole-bins` | `0` | Trous internes rebouchés ; `0` préserve les gaps étroits |
| `--gap-weight` | `0.0` | Pondération BCE des bins de gap proches des porteuses |
| `--gap-radius` | `2` | Rayon de la zone de gap pondérée |
| `--patience` | `20` | Époques sans amélioration avant arrêt |
| `--prediction-plots` | `3` | Nombre de figures de contrôle |
| `--device` | `auto` | `auto`, `cpu` ou `cuda` |
| `--amp` / `--no-amp` | activé | Mixed precision sur CUDA |

Augmenter `--patience` et `--max-samples` (0 = toutes les vues) permet
d'allonger l'entraînement. Pour un vrai apprentissage, générer au moins
quelques milliers de vues, le dataset actuel de 100 vues ne servant que de
validation fonctionnelle.

### Exemple de résultat

Run de référence sur 100 vues (early stopping, Dice de validation 0,9946) :

```text
Test : loss 0.0234  dice 0.9924  iou 0.9849  precision 0.9960  recall 0.9888
```

Run sur 2 000 vues avec `--gap-weight 10`, après réglage du post-traitement
sur 200 vues de validation (seuil 0,65, `min_interval_bins=6`,
`max_hole_bins=0`) :

```text
Validation : succès strict 184/200 (92,0 %)
Test       : loss 0.0499  dice 0.9968  iou 0.9937
             precision 0.9981  recall 0.9956
```

Run sur 2 500 vues, dont 500 cas supplémentaires de 0 à 10 porteuses
(seuil réglé à 0,70) :

```text
Validation : succès strict 235/250 (94,0 %)
Test       : loss 0.0235  dice 0.9963  iou 0.9926
             precision 0.9988  recall 0.9938
```

Run sur 3 500 vues, avec 1 000 cas supplémentaires de 0 à 50 porteuses et
100 kbaud à 60 Mbaud (seuil réglé à 0,65) :

```text
Validation : succès strict 336/350 (96,0 %)
Test       : loss 0.0338  dice 0.9967  iou 0.9935
             precision 0.9984  recall 0.9951
```

Run sur 4 500 vues, avec 1 000 cas supplémentaires à bords lissés
(seuil réglé à 0,40) :

```text
Validation : succès strict 417/450 (92,7 %)
Test       : loss 0.0535  dice 0.9968  iou 0.9936
             precision 0.9978  recall 0.9959
```

![Courbes d'entraînement](docs/unet_training_curves.png)

![Exemple de prédiction](docs/unet_prediction_example.png)

*En haut en vert : les intervalles de vérité terrain. En orange : les zones
prédites par le U-Net. Le Dice est calculé sur le masque binaire, pas sur les
intervalles.*

Ces chiffres sont obtenus sur seulement 10 vues de test, avec des spectres
simulés très proches du modèle de génération ; ils valident le pipeline, pas
la robustesse en conditions réelles.

### Sorties d'un run

```text
runs/unet/
├── best.pt                  # meilleur modèle (Dice de validation)
├── last.pt                  # dernier modèle
├── history.csv              # loss et métriques par époque
├── training_curves.png      # courbes de loss et de Dice
├── split.json               # identifiants des vues train/val/test
├── training_config.json     # hyperparamètres, device, normalisation
├── postprocess.json          # seuil et post-traitement réglés sur la validation
├── test_metrics.json        # Dice, IoU, précision, rappel sur le test
├── test_predictions.jsonl   # un enregistrement par vue de test
├── predictions/             # probabilité, masque et intervalles par vue
│   └── sample_XXXXXX.npz
└── prediction_plots/        # figures de contrôle
    └── sample_XXXXXX.png
```

Chaque fichier `predictions/sample_XXXXXX.npz` contient :

| Tableau | Description |
|---|---|
| `freq_hz` | Axe fréquentiel en Hz |
| `probability` | Probabilité par bin après sigmoïde |
| `pred_mask` | Masque binaire prédit |
| `true_mask` | Masque de vérité terrain |
| `pred_intervals_hz` | Intervalles prédits après post-traitement |
| `true_intervals_hz` | Intervalles de vérité terrain |

Chargement d'un checkpoint pour une utilisation ultérieure :

```python
import torch
from unet1d import UNet1D

checkpoint = torch.load("runs/unet/best.pt", map_location="cpu", weights_only=False)
model = UNet1D(**checkpoint["model_kwargs"])
model.load_state_dict(checkpoint["model_state"])
model.eval()

mean = checkpoint["norm_mean"]
std = checkpoint["norm_std"]
```

## Évaluation sur 100 nouveaux spectres

`evaluate_unet.py` mesure le taux de succès d'un modèle entraîné sur des
spectres **jamais vus pendant l'entraînement**. Par défaut, il génère lui-même
100 nouvelles vues avec la configuration du dataset de référence, mais une
graine différente.

### Lancement

```bash
python evaluate_unet.py \
    --checkpoint runs/unet_2500/best.pt \
    --reference-data-dir simulated_spectra \
    --output-dir runs/unet_2500/eval_100_full \
    --n-samples 100 \
    --generation-seed 2026
```

Le seuil et le post-traitement sont lus dans le checkpoint. Ils peuvent être
surchargés par `--threshold`, `--min-interval-bins` et `--max-hole-bins`.

Pour évaluer un dataset déjà généré :

```bash
python evaluate_unet.py \
    --checkpoint runs/unet_2500/best.pt \
    --new-data-dir /chemin/vers/spectres_nouveaux \
    --output-dir runs/unet_2500/eval_100_full
```

Pour évaluer un jeu à faible nombre de porteuses, le générer d'abord avec la
plage souhaitée :

```bash
python simulate_transponder.py \
    --n-samples 100 \
    --output-dir runs/unet_2500/eval_100_low/generated_spectra \
    --seed 2027 \
    --n-carriers-min 0 \
    --n-carriers-max 10

python evaluate_unet.py \
    --checkpoint runs/unet_2500/best.pt \
    --new-data-dir runs/unet_2500/eval_100_low/generated_spectra \
    --output-dir runs/unet_2500/eval_100_low
```

Pour n'évaluer qu'un sous-ensemble d'un run (par exemple la validation) :

```bash
python evaluate_unet.py \
    --checkpoint runs/unet_2500/best.pt \
    --new-data-dir data/simulated_2500 \
    --split-json runs/unet_2500/split.json \
    --split val \
    --output-dir runs/unet_2500/eval_val
```

### Critères de succès

Le script distingue trois niveaux :

- **succès masque** : Dice ≥ `--dice-threshold` (0,95 par défaut) et IoU
  ≥ `--iou-threshold` (0,90) sur le masque binaire ;
- **succès porteuses** : aucune porteuse manquée, aucune fausse alarme, avec
  un appariement intervalle vrai / intervalle prédit d'IoU ≥
  `--interval-iou-threshold` (0,50) ;
- **succès global** : les deux conditions à la fois (`--criterion both`).

Les tolérances sont réglables avec `--max-missed-carriers` et
`--max-extra-intervals`. Pour ne mesurer que le masque ou seulement les
porteuses, utiliser `--criterion mask` ou `--criterion carriers`.

### Résultat obtenu

Les 100 spectres sont générés avec la graine 2026, distincte de celle de
l'entraînement. Le seuil et le post-traitement sont lus automatiquement dans le
checkpoint, où ils ont été réglés sur le jeu de validation.

| Modèle | Jeu évalué | Succès global strict | Porteuses détectées |
|---|---|---:|---:|
| 100 vues, sans pondération | 10–50 porteuses | 44 / 100 (44,0 %) | 96,70 % |
| 2 000 vues, `--gap-weight 10` | 10–50 porteuses | 94 / 100 (94,0 %) | 99,97 % |
| **2 500 vues, dont 500 à 0–10** | 10–50 porteuses | **99 / 100 (99,0 %)** | **100,00 %** |
| **2 500 vues, dont 500 à 0–10** | 0–10 porteuses | **81 / 100 (81,0 %)** | **99,79 %** |
| **2 500 vues, dont 500 à 0–10** | 0–50 porteuses, ondulation ≤ 2 dB, ≤ 3 cycles | **98 / 100 (98,0 %)** | **99,92 %** |
| **3 500 vues, dont 1 000 à 0–50 / 60 Mbaud** | 10–50 porteuses | **99 / 100 (99,0 %)** | **100,00 %** |
| **3 500 vues, dont 1 000 à 0–50 / 60 Mbaud** | 0–10 porteuses | **85 / 100 (85,0 %)** | **100,00 %** |
| **3 500 vues, dont 1 000 à 0–50 / 60 Mbaud** | 0–50 porteuses, 100 kbaud–60 Mbaud | **95 / 100 (95,0 %)** | **100,00 %** |
| **3 500 vues, dont 1 000 à 0–50 / 60 Mbaud** | 0–50 porteuses, bords lissés 2 MHz | **95 / 100 (95,0 %)** | **99,96 %** |
| **4 500 vues, + 1 000 à 0–50 / 60 Mbaud lissées** | 0–50 porteuses, bords lissés 2 MHz (graine 2032) | **92 / 100 (92,0 %)** | **100,00 %** |

Détail du modèle 3 500 vues (`runs/unet_3500/best.pt`, seuil 0,65) :

- test interne : **336 / 350 (96,0 %)** ;
- 100 spectres 0–50 porteuses / 100 kbaud–60 Mbaud : **95 / 100 (95,0 %)**,
  2 425 / 2 425 porteuses détectées, 14 fausses alarmes ;
- 100 spectres 0–50 porteuses avec bords lissés sur 2 MHz (graine 2031) :
  **95 / 100 (95,0 %)**, 2 393 / 2 394 porteuses, 22 fausses alarmes. Avec la
  même graine mais des bords abrupts, le score est de 96 / 100 avec les mêmes
  2 393 porteuses : le lissage ne dégrade donc pas la détection. Une seule des
  22 fausses alarmes est située à moins de 1,5 MHz des bords ±36 MHz ;
- 100 spectres 10–50 porteuses : **99 / 100 (99,0 %)**, 3 063 / 3 063
  porteuses, 2 fausses alarmes ;
- 100 spectres 0–10 porteuses : **85 / 100 (85,0 %)**, 484 / 484 porteuses,
  54 fausses alarmes ;
- acquisition réelle `test5.json` : 57 / 60 porteuses du CFAR appariées,
  3 manquées, 2 fausses alarmes.

Le modèle 4 500 vues conserve les performances sur les spectres denses
(99 / 100 en 10–50 porteuses, 57 / 60 sur `test5`) mais régresse légèrement
sur les vues très peu chargées :

- 100 spectres 0–50 à bords lissés, graine 2032 : **92 / 100**, 2 169 / 2 169
  porteuses, 32 fausses alarmes ;
- 100 spectres 0–10 : **80 / 100**, 483 / 484 porteuses, 67 fausses alarmes.

Sur le même jeu graine 2032, le modèle 3 500 vues obtient 95 / 100 avec
18 fausses alarmes. L’ajout de 1 000 vues denses (moyenne ≈ 25 porteuses)
pousse donc le modèle à prédire davantage de porteuses dans les bandes vides.
Pour les cas à faible occupation, `runs/unet_3500/best.pt` reste le meilleur
checkpoint.

Détail du modèle 2 500 vues sur les 100 spectres à 10–50 porteuses
(`runs/unet_2500/best.pt`, seuil 0,70, `min_interval_bins=6`,
`max_hole_bins=0`) :

| Indicateur | Résultat |
|---|---:|
| Succès global (strict) | **99 / 100 (99,0 %)** |
| Succès masque | **100 / 100 (100,0 %)** |
| Dice moyen | 0,9965 |
| IoU moyen | 0,9930 |
| Porteuses détectées | 3 063 / 3 063 (100,00 %) |
| Porteuses manquées | 0 |
| Fausses alarmes | 1 (0,01 par vue) |

Sur un jeu séparé de 100 spectres à **0–10 porteuses** (graine 2027), le même
modèle obtient :

| Indicateur | Résultat |
|---|---:|
| Succès global (strict) | **81 / 100 (81,0 %)** |
| Succès masque | 99 / 100 (99,0 %) |
| Dice moyen | 0,9949 |
| Porteuses détectées | 483 / 484 (99,79 %) |
| Vues à 0 porteuse | 12 / 12 (100,0 %) |

Les 19 vues en échec sur ce jeu sont presque toutes des fausses alarmes dans
les larges bandes vides : le modèle confond parfois un sommet d'ondulation de
canal (jusqu'à 5 dB crête-à-crête) avec une porteuse de faible SNR. Ces
échecs sont corrélés à une ondulation plus forte et à un moyennage plus
faible, donc à un plancher de bruit plus fluctuant.

Avec une ondulation réduite à 2 dB et au plus 3 cycles, sur 100 spectres de
0 à 50 porteuses (graine 2028), le modèle atteint **98 / 100 (98,0 %)** :
100 % de succès masque, 2 441 / 2 443 porteuses détectées (99,92 %), aucune
fausse alarme. Les deux seules vues en échec sont des fusions de deux
porteuses accolées ; les 4 vues à 0 porteuse sont correctement prédites vides.

```bash
python simulate_transponder.py \
    --n-samples 100 \
    --output-dir runs/unet_2500/eval_100_0_50_ripple2/generated_spectra \
    --seed 2028 \
    --n-carriers-min 0 \
    --n-carriers-max 50 \
    --ripple-max-db 2 \
    --ripple-cycles-max 3

python evaluate_unet.py \
    --checkpoint runs/unet_2500/best.pt \
    --new-data-dir runs/unet_2500/eval_100_0_50_ripple2/generated_spectra \
    --output-dir runs/unet_2500/eval_100_0_50_ripple2
```

Détail du modèle 2 000 vues sur les 100 spectres à 10–50 porteuses
(`runs/unet_2000/best.pt`, seuil 0,65) :

| Indicateur | Résultat |
|---|---:|
| Succès global (strict) | **94 / 100 (94,0 %)** |
| Succès masque | **100 / 100 (100,0 %)** |
| Succès porteuses | 94 / 100 (94,0 %) |
| Dice moyen | 0,9968 |
| IoU moyen | 0,9936 |
| Porteuses détectées | 3 062 / 3 063 (99,97 %) |
| Porteuses manquées | 1 (0,03 %) |
| Fausses alarmes | 6 (0,06 par vue) |

Sur les 6 vues en échec, il reste une porteuse fusionnée avec une voisine,
deux fragments d'intervalle et quatre fausses alarmes isolées. La fusion de
porteuses accolées n'est donc plus le mode d'échec dominant.

Sur le modèle initial de 100 vues, 98 des 101 porteuses manquées étaient
absorbées dans un intervalle fusionné avec une voisine : c'est ce défaut que
la pondération des gaps et le volume de données ont corrigé.

À titre de sensibilité sur l'ancien modèle, en tolérant **une** porteuse
manquée par vue (`--max-missed-carriers 1`), le succès global passait de 44 %
à 68 %. Le critère strict par défaut reste 0 porteuse manquée et 0 fausse
alarme.

Exemple de vue en échec de l'ancien modèle :

![Exemple de vue en échec](docs/unet_eval_failure_example.png)

### Sorties

```text
runs/unet/eval_100_new/
├── generated_spectra/        # 100 nouveaux spectres et leur vérité terrain
├── predictions/              # probabilité, masque et intervalles par vue
├── carriers/                 # carriers.json par vue
│   └── sample_XXXXXX/
│       └── carriers.json
├── failures/                 # figures des vues en échec
├── summary.json              # taux de succès et métriques agrégées
├── per_sample.csv            # une ligne par vue
└── report.md                 # rapport lisible
```

`report.md` contient aussi les taux de détection par tranche de SNR et par
tranche de débit symbole.

## Acquisition IQ (`acquisition.json`) et GUI

En plus des spectres `.npz`, le détecteur accepte un descripteur
`acquisition.json` du projet
`RF_transpondeur_characterization_with_DVB_analysis` :

```json
{
  "descriptor": "acquisition",
  "version": "1.0",
  "f0_hz": 0.0,
  "sample_rate_hz": 40000000.0,
  "format": "int16_le",
  "signal_file": "signal.bin",
  "bandwidth_hz": 40000000.0,
  "scale": 0.25893451129542194,
  "full_scale": 32767.0,
  "n_samples": 4000000
}
```

Formats IQ pris en charge : `int16_le` et `float32_le`, entrelacés
`I0, Q0, I1, Q1, …`. Le signal est divisé par `scale` et limité à
`n_samples` s'il est déclaré. Le chemin de `signal_file` est résolu par
rapport au dossier du descripteur.

Le spectre est calculé par moyenne de périodogrammes : fenêtre de Hann,
FFT de 8192 points, 50 % de recouvrement et jusqu'à 256 segments. Le plancher
de bruit est ramené à 0 dB, comme dans les spectres d'entraînement, ce qui rend
la détection indépendante du facteur d'échelle du fichier IQ.

Après calcul, la PSD est **recadrée sur la bande déclarée** (`bandwidth_hz`)
puis rééchantillonnée à la résolution d'entraînement (9,765625 kHz par bin,
longueur multiple de 32). Cela supprime les flancs raides du filtre
passe-bande situés hors bande, qui étaient sinon vus comme des porteuses
géantes aux deux bords du spectre. Sur l'acquisition réelle `test5.json`
(Fs = 93,33 MHz, bande = 80 MHz), ce recadrage fait passer la détection de
30 à 60 porteuses, sans aucun intervalle artificiel à ±40 MHz.

### Ligne de commande

```bash
python detect_carriers.py \
    --checkpoint runs/unet_2500/best.pt \
    --acquisition /chemin/vers/acquisition.json \
    --output carriers.json
```

### GUI tkinter

```bash
python gui_detect.py --checkpoint runs/unet_2500/best.pt
```

ou, pour ouvrir directement un descripteur :

```bash
python gui_detect.py \
    --checkpoint runs/unet_2500/best.pt \
    --acquisition /chemin/vers/acquisition.json
```

La fenêtre permet de :

- choisir un `acquisition.json` ; le signal IQ est lu et le spectre s'affiche
  automatiquement ;
- générer un **cas simulé homogène aux jeux d'entraînement** avec le bouton
  « Générer un cas simulé… » : transpondeur de 72 MHz à 80 Msps, 0 à 50
  porteuses de 100 kbaud à 60 Mbaud, SNR de 1 à 20 dB, moyennage de 16 à 256,
  ondulation modulée par une vobulation lente secondaire et bords lissés sur
  2 MHz. La graine est aléatoire si le champ est vide, ou imposée pour
  reproduire exactement une vue ; le `.npz` correspondant peut être enregistré
  avec « Enregistrer le cas… » ;
- lancer la détection et régler le seuil, la largeur minimale et les trous
  rebouchés ;
- afficher le plancher de bruit estimé : courbe rouge sur le spectre, niveau
  médian/min/max dans la bande en haut à droite, case « Plancher estimé »
  pour l'afficher ou le masquer ; le checkpoint `runs/noise_floor_4500/best.pt`
  est trouvé automatiquement (ou le run `noise_floor*` le plus récent) ;
- visualiser les intervalles détectés sur le spectre et le tableau des
  porteuses (fréquence centrale RF, bande, SNR, bins, confiance). Sur un cas
  simulé, la vérité terrain est superposée en pointillés verts et la barre
  d'état indique les porteuses retrouvées, manquées et les fausses alarmes ;
- exporter le résultat en `carriers.json`. Pour un cas simulé qui n'a pas été
  enregistré explicitement, le spectre est aussi écrit à côté du JSON
  (`carriers_spectrum.npz`) afin que `source.signal_file` reste valide.

![GUI de détection](docs/gui_detect.png)

Sur un cas simulé (graine 5000, 22 porteuses), le U-Net retrouve les
**22 porteuses sur 22**, sans fausse alarme, et l'estimateur de plancher suit
l'ondulation du canal :

![GUI sur un cas simulé](docs/gui_detect_simulated.png)

Sur l'acquisition réelle `test5.json`, la GUI détecte 60 porteuses et élimine
les deux artefacts de bord du filtre passe-bande :

![GUI de détection sur test5](docs/gui_detect_test5.png)

Comparaison avec la détection CFAR du projet voisin (60 porteuses) :
**58 porteuses appariées, 2 manquées, 2 fausses alarmes**. Le seuil et la
largeur minimale restent ajustables dans la GUI pour affiner ce compromis.

## Estimateur annexe du plancher de bruit

Le plancher de bruit d'un transpondeur n'est pas constant : le gain du canal
et l'ondulation lente le font varier de plusieurs dB sur la bande. L'estimateur
scalaire historique (`médiane des bins non porteuses`) est de plus biaisé
lorsque les porteuses occupent une grande partie du spectre, et l'ancien mode
d'histogramme échoue sur les vues denses.

`noise_floor.py` fournit donc un **réseau de neurones annexe** qui estime le
plancher **bin par bin**. Il ne remplace pas le U-Net de détection : il sert à
obtenir un plancher local, puis des SNR par porteuse plus justes.

### Principe et cible

Dans les spectres simulés :

```text
PSD(f) = [signal(f) + bruit(f)] × gain_canal(f)
plancher attendu(f) = N0 × gain_canal(f)
```

Le plancher est lisse en fréquence, même masqué par les porteuses : le réseau
apprend à le reconstruire à partir des bins de bruit visibles et de la forme
du canal. Pour rester indépendant du niveau absolu de la PSD (acquisition
réelle à échelle arbitraire), l'entrée et la cible sont exprimées relativement
au **5ᵉ percentile** de la PSD dans la bande du transpondeur :

```text
entrée(f) = PSD(f) − P5        cible(f) = plancher(f) − P5
```

À l'inférence, on rajoute `P5` pour retrouver un plancher dans l'échelle de la
PSD d'entrée.

### Réseau et loss

- encodeur-décodeur 1D **sans connexions de saut** : le réseau ne peut pas
  recopier les porteuses bin par bin et produit une courbe lisse ;
- `base_channels=24`, `depth=5`, goulot à convolutions dilatées (1, 2, 4, 8)
  pour un champ réceptif global, GroupNorm, 12,1 M paramètres ;
- perte Huber pondérée : pleine dans la bande, réduite hors bande et sur les
  bins de porteuses, plus une pénalité de courbure et une contrainte sur le
  niveau moyen dans la bande.

### Entraînement

```bash
.venv/bin/python train_noise_floor.py \
    --data-dir data/simulated_2000 \
    --extra-data-dir data/simulated_low_500 \
    --extra-data-dir data/simulated_wide_1000 \
    --extra-data-dir data/simulated_wide_smooth_1000 \
    --output-dir runs/noise_floor_4500 \
    --epochs 100 --batch-size 16
```

Le run utilise 4 500 vues (3 600 / 450 / 450). Les datasets antérieurs à
`edge_taper_hz` sont relus avec une transition abrupte (0 Hz), comme lors de
leur génération.

### Résultats

Sur le jeu de test interne (450 vues, erreur en dB) :

| Métrique | Valeur |
| --- | --- |
| MAE dans la bande | **0,100 dB** |
| RMSE dans la bande | 0,156 dB |
| Biais | +0,003 dB |
| MAE sur les bins de bruit | 0,058 dB |
| MAE sur les bins de porteuses | 0,117 dB |
| MAE du plancher global | **0,036 dB** |

Évaluation sur des vues simulées externes (100 vues chacune) :

| Jeu | MAE bande | MAE globale | Médiane scalaire (MAE courbe / globale) |
| --- | --- | --- | --- |
| Bords lissés (`taper_100`) | 0,100 dB | 0,038 dB | 0,63 / 0,23 dB |
| Spectres complets (`full_100`) | 0,082 dB | 0,031 dB | 0,76 / 0,32 dB |
| Peu de porteuses (`low_100`) | 0,117 dB | 0,042 dB | 0,66 / 0,27 dB |

L'estimateur neuronal divise donc l'erreur de plancher par 5 à 8 par rapport
à la médiane scalaire.

Sur l'acquisition réelle `test5.json` (2,5 s, PSD Welch moyennée sur 256
segments), le plancher médian estimé est **−0,51 dB** :

![Plancher de bruit estimé sur test5](docs/noise_floor_test5.png)

### Affinage sur 1 000 nouveaux cas

Un dataset supplémentaire de 1 000 vues a été généré avec les mêmes
paramètres que `simulated_wide_smooth_1000` (0 à 50 porteuses, 100 kbaud à
60 Mbaud, bords lissés sur 2 MHz) mais une graine différente, puis le modèle
`runs/noise_floor_4500` a été affiné dessus :

```bash
.venv/bin/python simulate_transponder.py \
    --n-samples 1000 \
    --output-dir data/simulated_wide_smooth_extra_1000 \
    --seed 4001 \
    --n-carriers-min 0 --n-carriers-max 50 \
    --symbol-rate-min-kbaud 100 --symbol-rate-max-mbaud 60

.venv/bin/python train_noise_floor.py \
    --data-dir data/simulated_wide_smooth_extra_1000 \
    --output-dir runs/noise_floor_4500_ft1000 \
    --init-checkpoint runs/noise_floor_4500/best.pt \
    --epochs 60 --batch-size 16 --lr 2e-4 --patience 12
```

Le dataset contient 20 vues sans porteuse et 25 210 porteuses au total
(médiane 26 par vue). L'affinage utilise 800 vues d'entraînement, 100 de
validation et 100 de test.

Comparaison avec le modèle de base, sur 100 vues par jeu :

| Jeu | Base : MAE / globale | Affiné : MAE / globale |
| --- | --- | --- |
| Nouveau test (vues 4001) | 0,0996 / 0,0354 dB | 0,1008 / **0,0321 dB** |
| Bords lissés (`taper_100`) | **0,1001** / **0,0383 dB** | 0,1033 / 0,0386 dB |
| Spectres complets (`full_100`) | **0,0818** / **0,0307 dB** | 0,0893 / 0,0321 dB |
| Peu de porteuses (`low_100`) | **0,1170** / **0,0422 dB** | 0,1266 / 0,0425 dB |

L'affinage apporte un léger gain sur le **plancher global** des nouvelles
vues (−9 %), mais dégrade le MAE par bin et les jeux externes : le modèle
`runs/noise_floor_4500/best.pt` reste donc la référence par défaut. Le
checkpoint affiné est conservé dans `runs/noise_floor_4500_ft1000/` et
l'option `--init-checkpoint` permet de reproduire ou de poursuivre
l'entraînement.

### Deuxième lot : 2 000 cas cumulés

Un second lot de 1 000 vues a été généré avec la graine 4002 dans
`data/simulated_wide_smooth_extra_1000_b`, puis concaténé au premier lot. Le
modèle de base a cette fois été affiné sur les **2 000 vues cumulées**, avec
1 600 vues d'entraînement, 200 de validation et 200 de test :

```bash
.venv/bin/python train_noise_floor.py \
    --data-dir data/simulated_wide_smooth_extra_1000 \
    --extra-data-dir data/simulated_wide_smooth_extra_1000_b \
    --output-dir runs/noise_floor_4500_ft2000 \
    --init-checkpoint runs/noise_floor_4500/best.pt \
    --epochs 60 --batch-size 16 --lr 1e-4 --patience 12
```

Meilleure époque : **26** ; MAE de validation 0,0905 dB ; sur les 200 vues de
test, MAE dans la bande **0,1000 dB** et plancher global **0,0371 dB**.

Comparaison avec le modèle de base :

| Jeu | Base : MAE / globale | Affiné 2 000 : MAE / globale |
| --- | --- | --- |
| Nouveau test (200 vues) | 0,1029 / 0,0386 dB | **0,1000** / **0,0371 dB** |
| Ancien test 4 500 (450 vues) | **0,1001** / **0,0359 dB** | 0,1008 / 0,0367 dB |
| Bords lissés (`taper_100`) | 0,1001 / 0,0383 dB | **0,0994** / **0,0380 dB** |
| Spectres complets (`full_100`) | **0,0818** / 0,0307 dB | 0,0832 / **0,0295 dB** |
| Peu de porteuses (`low_100`) | 0,1170 / 0,0422 dB | **0,1166** / **0,0391 dB** |

Le second affinage améliore légèrement les nouvelles vues et le plancher
global, et reste quasi identique sur l'ancien jeu de test. Le gain n'est pas
assez net pour changer la référence par défaut : `runs/noise_floor_4500` est
conservé dans la GUI, tandis que `runs/noise_floor_4500_ft2000` peut être
sélectionné explicitement.

### Affinage sur 1 000 cas à ondulation modulée

Un nouveau lot de 1 000 vues a été généré avec le modèle de plancher incluant
la **vobulation lente secondaire** qui module l'amplitude de l'ondulation
(graine 5001, 0–50 porteuses, 100 kbaud–60 Mbaud, bords lissés 2 MHz) :

```bash
.venv/bin/python simulate_transponder.py \
    --n-samples 1000 \
    --output-dir data/simulated_wide_smooth_mod_1000 \
    --seed 5001 \
    --n-carriers-min 0 --n-carriers-max 50 \
    --symbol-rate-min-kbaud 100 --symbol-rate-max-mbaud 60
```

Le dataset contient 14 vues sans porteuse, 25 642 porteuses au total et
654 vues dont l'ondulation est effectivement modulée. Les deux réseaux ont
été affinés depuis leurs checkpoints de référence sur ce lot (800 / 100 / 100) :

```bash
# Estimateur de plancher
.venv/bin/python train_noise_floor.py \
    --data-dir data/simulated_wide_smooth_mod_1000 \
    --output-dir runs/noise_floor_4500_mod_ft1000 \
    --init-checkpoint runs/noise_floor_4500/best.pt \
    --epochs 60 --batch-size 16 --lr 2e-4 --patience 12

# U-Net de détection (nouvelle option --init-checkpoint)
.venv/bin/python train_unet.py \
    --data-dir data/simulated_wide_smooth_mod_1000 \
    --output-dir runs/unet_3500_mod_ft1000 \
    --init-checkpoint runs/unet_3500/best.pt \
    --epochs 50 --batch-size 8 --lr 2e-4 --patience 12
```

#### Estimateur de plancher

Meilleure époque : **14** (early stopping à 26). Comparaison par jeu
(100 vues, sauf l'ancien test 4 500 qui en compte 450) :

| Jeu | Base 4 500 : MAE / globale | Affiné modulé : MAE / globale |
| --- | --- | --- |
| Nouveau test modulé | 0,1443 / **0,0563** dB | **0,1267** / 0,0578 dB |
| Ancien test 4 500 (450 vues) | **0,1001** / **0,0359** dB | 0,1165 / 0,0441 dB |
| Bords lissés (`taper_100`) | **0,1001** / **0,0383** dB | 0,1130 / 0,0465 dB |
| Spectres complets (`full_100`) | **0,0818** / **0,0307** dB | 0,1029 / 0,0377 dB |
| Peu de porteuses (`low_100`) | **0,1170** / **0,0422** dB | 0,1377 / 0,0509 dB |

L'affinage réduit la MAE dans la bande de 12 % sur les vues modulées
(0,1443 → 0,1267 dB), au prix d'une dégradation d'environ 15 % sur les vues
à amplitude constante. Le checkpoint historique reste donc la référence par
défaut ; `runs/noise_floor_4500_mod_ft1000/best.pt` est à privilégier quand
les ondulations modulées sont attendues.

#### U-Net de détection

Meilleure époque : **11** (early stopping à 23) ; post-traitement réglé sur la
validation : seuil 0,90, `min_interval_bins=5`, `max_hole_bins=0`.

| Jeu (100 vues) | Base 3 500 | Affiné modulé |
| --- | --- | --- |
| Nouveau test modulé, succès strict | 94 / 100 | **96 / 100** |
| Porteuses détectées (test modulé) | 2 721 / 2 722 | **2 722 / 2 722** |
| Fausses alarmes (test modulé) | 28 | **8** |
| Bords lissés (`taper_100`) | 95 / 100, 22 FA | 95 / 100, **13 FA** |
| Spectres complets (`full_100`) | 99 / 100, 2 FA | 99 / 100, **1 FA** |
| Peu de porteuses (`low_100`) | 85 / 100, 54 FA | **87 / 100**, **44 FA** |

L'affinage améliore le nouveau cas modulé (96 % contre 94 %, plus aucune
porteuse manquée ni fusion, fausses alarmes divisées par 3,5) tout en
maintenant ou améliorant légèrement les jeux de test historiques. Le
checkpoint est disponible dans `runs/unet_3500_mod_ft1000/best.pt`.

La figure ci-dessous montre 20 cas représentatifs du lot modulé (1 vue sans
porteuse, 3 vues à amplitude constante, 16 vues modulées sur 1 à 3 cycles ;
0 à 50 porteuses ; ondulation de 0,32 à 4,90 dBpp) avec la vérité terrain et
l'estimation du réseau affiné :

![20 cas représentatifs de planchers de bruit simulés](docs/noise_floor_20_cases.png)

#### Entraînement depuis zéro sur 1 000 cas modulés

Un second lot indépendant de 1 000 cas modulés a été généré avec la graine
6001 (`data/simulated_wide_smooth_mod_scratch_1000` : 20 vues sans porteuse,
24 972 porteuses, 607 vues modulées), puis les deux réseaux ont été
**réentraînés depuis zéro** avec leur configuration de référence (800 / 100 /
100, 100 époques, apprentissage 1e-3) :

```bash
.venv/bin/python simulate_transponder.py \
    --n-samples 1000 \
    --output-dir data/simulated_wide_smooth_mod_scratch_1000 \
    --seed 6001 \
    --n-carriers-min 0 --n-carriers-max 50 \
    --symbol-rate-min-kbaud 100 --symbol-rate-max-mbaud 60

.venv/bin/python train_noise_floor.py \
    --data-dir data/simulated_wide_smooth_mod_scratch_1000 \
    --output-dir runs/noise_floor_mod_scratch_1000 \
    --epochs 100 --batch-size 16

.venv/bin/python train_unet.py \
    --data-dir data/simulated_wide_smooth_mod_scratch_1000 \
    --output-dir runs/unet_mod_scratch_1000 \
    --epochs 100 --batch-size 16 --gap-weight 10 --amp
```

Sur les 100 vues de test de ce lot, l'estimateur de plancher réentraîné
depuis zéro (meilleure époque 90) obtient une MAE dans la bande de
**0,2268 dB** (RMSE 0,3437 dB, plancher global 0,0969 dB), contre 0,1521 dB
pour le modèle 4 500 historique et 0,1384 dB pour le modèle affiné modulé.
Sans préentraînement, les 1 000 vues ne suffisent pas à atteindre la
précision des modèles entraînés sur 4 500 vues ou affinés depuis ceux-ci.

Le U-Net réentraîné depuis zéro (meilleure époque 96, seuil 0,65,
`min_interval_bins=6`) atteint **85 / 100** de succès strict sur ce même test,
avec 2 379 porteuses dont 2 374 détectées et 20 fausses alarmes. Sur le même
jeu, le modèle 3 500 historique obtient 89 / 100 et le modèle affiné modulé
92 / 100. Les checkpoints sont conservés dans
`runs/noise_floor_mod_scratch_1000/` et `runs/unet_mod_scratch_1000/`.

#### Entraînement depuis zéro sur 3 000 cas modulés

Le même entraînement depuis zéro a été refait avec un lot de **3 000** cas
modulés indépendants (graine 7001,
`data/simulated_wide_smooth_mod_scratch_3000` : 64 vues sans porteuse,
74 165 porteuses, 1 854 vues modulées), toujours en 90 / 10 / 10
(2 400 / 300 / 300) sur 100 époques :

```bash
.venv/bin/python simulate_transponder.py \
    --n-samples 3000 \
    --output-dir data/simulated_wide_smooth_mod_scratch_3000 \
    --seed 7001 \
    --n-carriers-min 0 --n-carriers-max 50 \
    --symbol-rate-min-kbaud 100 --symbol-rate-max-mbaud 60

.venv/bin/python train_noise_floor.py \
    --data-dir data/simulated_wide_smooth_mod_scratch_3000 \
    --output-dir runs/noise_floor_mod_scratch_3000 \
    --epochs 100 --batch-size 16

.venv/bin/python train_unet.py \
    --data-dir data/simulated_wide_smooth_mod_scratch_3000 \
    --output-dir runs/unet_mod_scratch_3000 \
    --epochs 100 --batch-size 16 --gap-weight 10 --amp
```

Estimateur de plancher (meilleure époque 92). Sur les 300 vues de test de ce
lot :

| Modèle | MAE bande | RMSE | Plancher global |
| --- | --- | --- | --- |
| Base 4 500 | 0,1241 dB | 0,2005 dB | 0,0494 dB |
| Affiné modulé | **0,1182 dB** | 0,1937 dB | **0,0487 dB** |
| Depuis zéro, 1 000 cas | 0,2027 dB | 0,3325 dB | 0,0884 dB |
| Depuis zéro, 3 000 cas | 0,1242 dB | **0,1912 dB** | 0,0547 dB |

Avec 3 000 cas, l'estimateur réentraîné depuis zéro rejoint quasiment le
modèle 4 500 en MAE dans la bande (0,1242 contre 0,1241 dB) et obtient un
RMSE légèrement meilleur (0,1912 contre 0,2005 dB). Il reste un peu en
retrait sur le plancher global et les jeux externes (`taper_100` : 0,1195 dB,
`full_100` : 0,1187 dB, `low_100` : 0,1553 dB), mais comble l'essentiel de
l'écart observé avec 1 000 cas.

U-Net de détection (meilleure époque 94, seuil 0,75,
`min_interval_bins=6`, `max_hole_bins=1`) :

| Modèle | Succès strict | Masque | Porteuses | Fausses alarmes |
| --- | --- | --- | --- | --- |
| Base 3 500 | 284 / 300 (94,7 %) | 298 / 300 | 7 861 / 7 862 | 53 |
| Affiné modulé | **291 / 300 (97,0 %)** | 298 / 300 | **7 862 / 7 862** | **27** |
| Depuis zéro, 3 000 cas | 284 / 300 (94,7 %) | 298 / 300 | 7 861 / 7 862 | 44 |

Le U-Net réentraîné sur 3 000 cas égale le modèle 3 500 en succès strict et
réduit les fausses alarmes (44 contre 53), tout en restant derrière le modèle
affiné modulé (97 %). Les checkpoints sont dans
`runs/noise_floor_mod_scratch_3000/` et `runs/unet_mod_scratch_3000/`.

### Utilisation

```bash
# Spectre simulé ou PSD déjà calculée
.venv/bin/python estimate_noise_floor.py \
    --checkpoint runs/noise_floor_4500/best.pt \
    --spectrum data/simulated_wide_smooth_1000/spectra/sample_000000.npz \
    --output noise_floor.json --plot noise_floor.png

# Acquisition IQ décrite par acquisition.json
.venv/bin/python estimate_noise_floor.py \
    --checkpoint runs/noise_floor_4500/best.pt \
    --acquisition /chemin/vers/acquisition.json \
    --output noise_floor.json --plot noise_floor.png
```

Le JSON produit contient la courbe `noise_floor.level_db` alignée sur
`frequency_hz`, ainsi que `global_floor_db` (médiane dans la bande),
`mean_floor_db`, `min_floor_db`, `max_floor_db` et la référence
`reference_db`. Si `--checkpoint` est omis, le même mécanisme de recherche
automatique que la GUI est utilisé.

### Intégration à `carriers.json` et à la GUI

`detect_carriers.py` accepte `--noise-floor-checkpoint` : le plancher par bin
remplace alors la médiane scalaire, `noise_floor.level_db` n'est plus constant
et le SNR de chaque porteuse est calculé avec le plancher local sous son
support.

```bash
.venv/bin/python detect_carriers.py \
    --checkpoint runs/unet_3500/best.pt \
    --acquisition /chemin/vers/acquisition.json \
    --noise-floor-checkpoint runs/noise_floor_4500/best.pt \
    --output carriers.json
```

La GUI trouve automatiquement le checkpoint de l'estimateur
(`runs/noise_floor_4500/best.pt`, sinon le run `noise_floor*` le plus récent) :
le plancher est tracé en rouge sur le spectre et utilisé dans l'export. La
case « Plancher estimé » permet de le masquer ou de le réafficher. Un
checkpoint explicite reste possible :

```bash
.venv/bin/python gui_detect.py \
    --checkpoint runs/unet_3500/best.pt \
    --noise-floor-checkpoint runs/noise_floor_4500/best.pt
```

![GUI avec plancher de bruit par bin](docs/gui_detect_noise_floor.png)

> **Limite** : l'estimateur est entraîné sur des canaux simulés (ondulation
> sinusoïdale, transition de bord). Sur une acquisition réelle, il fournit une
> courbe plausible et robuste, mais le plancher absolu dépend du calibrage et
> du traitement Welch ; les SNR locaux restent à interpréter avec la marge
> `cfar_margin_db`.
>
> Les checkpoints historiques (`runs/unet_*`, `runs/noise_floor_4500`) ont été
> entraînés avant l'ajout de la modulation lente de l'ondulation. Les runs
> `runs/unet_3500_mod_ft1000` et `runs/noise_floor_4500_mod_ft1000` ont été
> affinés sur 1 000 cas modulés (voir la section « Affinage sur 1 000 cas à
> ondulation modulée »).

## Détection d'un spectre unique et `carriers.json`

`detect_carriers.py` exécute le U-Net sur un fichier `.npz` ou une acquisition
IQ (`--acquisition`) et écrit un `carriers.json` au format du détecteur CFAR
du projet `RF_transpondeur_characterization_with_DVB_analysis` :

```bash
python detect_carriers.py \
    --checkpoint runs/unet_2500/best.pt \
    --spectrum runs/unet_2500/eval_100_low/generated_spectra/spectra/sample_000000.npz \
    --output carriers.json
```

Le seuil et le post-traitement sont lus dans le checkpoint, puis peuvent être
surchargés par `--threshold`, `--min-interval-bins` et `--max-hole-bins`. Le
paramètre `--f0-hz` permet d'ajouter une fréquence RF absolue aux champs
`*_rf_hz`.

Le fichier produit reprend les clés du détecteur d'origine :

| Niveau | Champs principaux |
|---|---|
| racine | `detector`, `version`, `source`, `spectrum`, `detection`, `noise_floor`, `n_carriers`, `carriers` |
| `source` | `signal_file`, `format`, `f0_hz`, `sample_rate_hz`, `transponder_bandwidth_hz`, `n_bins`, `scale`, `full_scale` |
| `spectrum` | `method`, `nperseg`, `n_segments`, `frequency_resolution_hz`, `n_bins_in_band` |
| `detection` | `method`, `model`, `threshold`, `min_interval_bins`, `max_hole_bins`, `min_bandwidth_hz` |
| porteuse | `id`, `center_freq_hz`, `bandwidth_hz`, `occupied_band_hz`, `snr_db`, `peak_psd_db`, `noise_psd_db`, `cfar_margin_db`, `support_bins`, `frequency_resolution_hz`, `bandwidth_resolution_limited`, `center_freq_rf_hz`, `occupied_band_rf_hz` |

Les champs `detection_confidence` et `max_probability` sont ajoutés par le
détecteur U-Net. Les champs d'analyse et de démodulation du projet voisin
(`measured_symbol_rate_hz`, `measured_rolloff`, `measured_modulation`,
`is_dvb`) sont présents mais valent `null`/`false` : ils nécessitent les IQ de
chaque porteuse, que ce détecteur PSD ne produit pas.

`evaluate_unet.py` et `train_unet.py` écrivent aussi un `carriers.json` par vue
dans `carriers/sample_XXXXXX/carriers.json`. Lorsqu'une évaluation ne porte que
sur une seule vue, une copie est également écrite à la racine du dossier de
sortie sous le nom `carriers.json`.

## Modèle de simulation

### Bande de base complexe

Le signal est modélisé en **bande de base complexe** à `Fe = 80 MHz`. L'axe des
fréquences est donc `[-Fe/2, +Fe/2] = [-40, +40] MHz`, et le transpondeur de
72 MHz occupe `[-36, +36] MHz`. C'est cohérent avec un échantillonnage I/Q à
80 Msps ; un échantillonnage réel à 80 Msps ne pourrait pas couvrir 72 MHz.

Chaque vue contient `n_fft = 8192` bins par défaut, soit une résolution de
`80e6 / 8192 ≈ 9,77 kHz`.

### Porteuses

- Nombre de porteuses : 10 à 50 par défaut, mais la plage est configurable,
  y compris jusqu'à 0 porteuse (`--n-carriers-min 0`). Une vue sans porteuse
  ne contient alors que le bruit et l'ondulation de canal, avec un masque et
  une liste d'intervalles vides.
- Rythme symbole : tirage log-uniforme dans la plage demandée, puis contraint
  au budget fréquentiel du transpondeur.
- Rolloff SRRC : 0,05 à 0,40 par pas de 0,05.
- Supports disjoints, avec possibilité d'espacements très faibles. Par défaut,
  l'espacement minimal visé est de 2 bins FFT (≈ 19,5 kHz), afin que deux
  porteuses accolées restent séparables dans le masque binaire. Si la
  résolution FFT est volontairement réduite, ce minimum est abaissé
  automatiquement pour rester faisable.
- SNR intégré sur le support occupé, entre 1 et 20 dB, avant bruit additif.

La PSD d'une porteuse suit le gabarit `|H(f)|²` d'un filtre SRRC. Elle est
normalisée pour que la puissance totale intégrée soit
`SNR_lin * N0 * BW_occupée`, où `N0` est la PSD du bruit.

Conséquence : sur le spectre tracé, le niveau du plateau vaut approximativement
`10 log10(1 + SNR_lin * (1 + rolloff))` au-dessus du plancher de bruit (le
signal et le bruit s'ajoutent ; le facteur `1 + rolloff` vient de la
normalisation du gabarit SRRC). Le SNR stocké dans les métadonnées reste le
rapport signal/bruit intégré.

### Bruit et moyennage

Le script ne reconstruit pas un long signal temporel : il synthétise
directement des périodogrammes complexes, ce qui est équivalent pour une vue
PSD et beaucoup plus efficace.

- Bruit complexe gaussien de PSD moyenne `N0 = 1` par bin. Les niveaux sont
  donc relatifs (pas en dBm) ; le plancher de bruit moyen est à 0 dB.
- Phase du signal randomisée à chaque période pour représenter la modulation.
- Moyennage de 16, 32, 64, 128 ou 256 périodogrammes, tiré uniformément.
- Les fluctuations de bruit suivent donc naturellement la statistique d'un
  périodogramme moyenné.

### Canal transpondeur

Une ondulation sinusoïdale en puissance est appliquée à l'intérieur du
transpondeur :

- amplitude crête-à-crête de 0 à 5 dB ;
- 0 à 5 cycles sur la bande ;
- phase aléatoire ;
- 0 cycle signifie pas d'ondulation ;
- l'amplitude peut être modulée par une **vobulation lente secondaire** :
  `A(u) = 1 + profondeur * cos(2π * cycles_mod * u + phase_mod)`, avec 0 à
  3 cycles de modulation et une profondeur de 0 à 0,6 (l'amplitude locale
  varie alors entre 0,4 et 1,6 fois l'amplitude nominale). La modulation est
  réglée par `ripple_mod_depth_max` et `ripple_mod_cycles_max`
  (`--ripple-mod-depth-max`, `--ripple-mod-cycles-max`) ; 0 cycle ou une
  profondeur nulle redonne une amplitude constante. Les jeux de données
  antérieurs à cette option restent relus avec une amplitude constante.

Le gain du canal est appliqué au signal et au bruit dans la bande du
transpondeur. Le bruit hors transpondeur reste au niveau nominal.

Sans précaution, l'ondulation crée une **marche** au bord du transpondeur :
le gain vaut 1 à l'extérieur, mais la valeur du cosinus à l'intérieur est
arbitraire, ce qui donne un saut de plusieurs dB en entrant dans la bande.
Le gain est donc ramené progressivement à 0 dB sur `edge_taper_hz`
(2 MHz par défaut, réglable avec `--edge-taper-mhz`) grâce à une transition
en cosinus surélevé. Le gain et sa pente sont continus aux deux bords.

![Transition douce aux bords du transpondeur](docs/edge_taper.png)

*En haut : transition brutale (`--edge-taper-mhz 0`). En bas : transition
douce sur 2 MHz. Le saut de plancher mesuré juste à l'entrée de la bande passe
de plusieurs dB à moins de 0,5 dB.*

### Placement des porteuses

1. Tirage du nombre de porteuses, des rolloffs et des SNR.
2. Tirage de rythmes symboles log-uniforme, puis mise à l'échelle sous
   contraintes (`Rs >= 100 kbaud`, budget fréquentiel).
3. Répartition des gaps, avec une proportion de gaps forcés au minimum pour
   obtenir des porteuses presque accolées.
4. Vérification que les supports sont disjoints et restent dans les 72 MHz.

## Sorties

Pour chaque vue, un fichier `spectra/sample_XXXXXX.npz` contient :

| Tableau | Forme | Description |
|---|---|---|
| `freq_hz` | `(n_fft,)` | Axe fréquentiel en Hz, bande de base centrée |
| `psd_db` | `(n_fft,)` | PSD moyennée en dB |
| `psd_linear` | `(n_fft,)` | PSD linéaire (reconstruite depuis `psd_db`) |
| `mask` | `(n_fft,)` | Masque binaire : 1 dans un support de porteuse |
| `intervals_hz` | `(n_carriers, 2)` | Intervalles `[début, fin]` en Hz |
| `carrier_center_hz` | `(n_carriers,)` | Fréquences centrales |
| `carrier_start_hz` | `(n_carriers,)` | Débuts des supports |
| `carrier_end_hz` | `(n_carriers,)` | Fins des supports |
| `carrier_symbol_rate_hz` | `(n_carriers,)` | Rythmes symboles |
| `carrier_rolloff` | `(n_carriers,)` | Rolloffs SRRC |
| `carrier_snr_db` | `(n_carriers,)` | SNR intégrés |
| `n_avg`, `ripple_*`, `transponder_*` | scalaires | Paramètres de la vue |

Le fichier `metadata.jsonl` reprend ces informations en JSON, une ligne par
vue, avec le chemin du fichier `.npz`. Le fichier `config.json` contient la
configuration complète de la génération.

Exemple de lecture :

```python
import numpy as np

with np.load("data/simulated/spectra/sample_000000.npz") as data:
    freq = data["freq_hz"]          # Hz, de -40 à +40 MHz
    psd_db = data["psd_db"]         # PSD moyennée
    mask = data["mask"]             # cible U-Net
    intervals = data["intervals_hz"]  # vérité terrain
```

Utilisation directe comme module :

```python
import numpy as np
from simulate_transponder import SimConfig, generate_sample

cfg = SimConfig()
sample = generate_sample(cfg, np.random.default_rng(0), sample_id=0)

print(sample.psd_db.shape)       # (8192,)
print(sample.intervals_hz[:3])   # 3 premiers intervalles [début, fin] en Hz
```

## Tests

```bash
python3 -m pytest -q
```

Les tests vérifient notamment :

- le support et la normalisation du gabarit SRRC ;
- l'absence de chevauchement des porteuses ;
- le respect de la bande du transpondeur ;
- la cohérence entre `mask` et `intervals_hz` ;
- la reproductibilité à graine fixée ;
- les vues sans porteuse et les masques vides ;
- la concaténation de datasets supplémentaires ;
- la lecture des descripteurs `acquisition.json` et des fichiers IQ
  `int16_le`/`float32_le` ;
- le recadrage de la PSD sur la bande déclarée et l'élimination des flancs de
  filtre passe-bande ;
- l'écriture des fichiers de dataset ;
- la génération des vues PNG d'ensemble et individuelles ;
- la forme de sortie du U-Net, la loss et le découpage train/val/test ;
- un entraînement complet court sur CPU avec écriture des prédictions ;
- l'appariement IoU des intervalles et une évaluation complète sur des
  spectres neufs.

## Points d'attention physiques

### Plage des rythmes symboles

La plage par défaut est de **100 kbaud à 40 Mbaud** ; le dataset étendu à
3 500 vues inclut des cas jusqu'à **60 Mbaud**. Une porteuse à 40 Mbaud occupe
`Rs * (1 + rolloff)`, soit 42 à 56 MHz selon le rolloff ; à 60 Mbaud, elle
occupe 63 à 84 MHz. Elle ne peut donc coexister qu'avec des porteuses très
étroites dans un transpondeur de 72 MHz, et les rolloffs élevés sont
automatiquement ramenés au budget fréquentiel disponible.

Le générateur respecte la borne demandée et ajuste les largeurs au budget
fréquentiel. La majorité des vues ont des débits plus faibles, puisque 0 à
50 porteuses se partagent la bande ; les débits élevés apparaissent surtout
lorsque le nombre de porteuses est faible.

### Nombre de porteuses et rythme minimal

Avec 50 porteuses à 100 kbaud et un rolloff de 0,05, l'occupation minimale est
d'environ 5,25 MHz, ce qui reste compatible avec les 72 MHz. Le générateur
vérifie donc toujours la faisabilité géométrique.

### Axe des fréquences

Les intervalles sont donnés en bande de base, autour de 0 Hz. Pour obtenir une
fréquence RF absolue, ajouter la fréquence centrale du transpondeur à
`freq_hz` et aux bornes des intervalles.
# RF_ML_detection
