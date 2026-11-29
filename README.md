<div align="center">

# CodecScope

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-requis-5CB85C?logo=ffmpeg&logoColor=white)
![Architecture](https://img.shields.io/badge/architecture-modulaire-6F42C1)

**17 codecs. Des métriques. Le meilleur pipeline, sans boîte noire.**

<img src="docs/screenshots/demo.gif" width="720" alt="Démo de CodecScope : dépôt d’un fichier, analyse en direct et comparaison des pipelines">
<p><em>Démo — du dépôt du fichier au meilleur pipeline, avec barre de progression, métriques et export.</em></p>

[Démarrage rapide](#démarrage-rapide) · [Utilisation](#utilisation-pas-à-pas) · [Pendant l’analyse](#étapes-visibles-pendant-lanalyse) · [Résultats](#lire-les-résultats) · [Captures](#preuves--captures-décran) · [Limites](#limites--faq)

</div>

---

## Démarrage rapide

Prérequis : **Python ≥ 3.10**, `ffmpeg` et `ffprobe`. Le projet fonctionne sur **Windows, macOS et Linux** ; les dépendances Python sont les mêmes sur les trois systèmes.

### 1. Vérifier Python

| Système | Commande |
|---|---|
| Windows | `py -3 --version` (ou `python --version`) |
| macOS / Linux | `python3 --version` |

### 2. Installer FFmpeg et ffprobe

| Système | Commande |
|---|---|
| Windows | `winget install --id Gyan.FFmpeg -e` |
| macOS (Homebrew) | `brew install ffmpeg` |
| Linux — Debian/Ubuntu | `sudo apt install ffmpeg` |
| Linux — Fedora | `sudo dnf install ffmpeg` |
| Linux — Arch | `sudo pacman -S ffmpeg` |

Sur Windows, `choco install ffmpeg` ou `scoop install ffmpeg` fonctionnent aussi. Selon la distribution Linux, un dépôt additionnel peut être nécessaire (RPM Fusion sur Fedora). **Redémarrez le terminal** après l’installation pour que les exécutables soient dans le `PATH`, puis vérifiez :

```bash
ffmpeg -version
ffprobe -version
```

### 3. Créer l’environnement et installer les dépendances

Depuis ce dossier.

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si PowerShell refuse l’activation, autorisez-la pour la session en cours : `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, puis relancez `.venv\Scripts\Activate.ps1`.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Une fois l’environnement activé, utilisez `python` sur tous les systèmes. Vérification rapide :

```bash
python -c "import streamlit, numpy, PIL, scipy, skimage; print('OK')"
```

### 4. Lancer l’application

```bash
streamlit run defi2.py
```

L’application s’ouvre sur `http://localhost:8501`. Le navigateur accepte les fichiers jusqu’à **1 Go (1024 Mo)** : la limite est définie par `server.maxUploadSize` dans `.streamlit/config.toml` et vérifiée aussi par `MAX_UPLOAD_MB` dans `compression/config.py`.

`7z` est facultatif (il améliore 7-Zip ; `winget install --id 7zip.7zip -e`, `brew install p7zip` ou `sudo apt install p7zip-full`). `cjb2` et `ddjvu` sont facultatifs aussi : sans eux, DjVu utilise un pipeline document de repli.

---

## Utilisation pas à pas

1. **Réglez l’objectif** dans la barre latérale.
   - *Réduction cible* : 70 % par défaut (de 50 à 95 %).
   - *SSIM minimum* : 0,95 par défaut, réglable jusqu’à 0,999. Les fichiers texte restent toujours sans perte (SSIM = 1).
   - *Mode* : **Rapide** (moins d’essais), **Équilibré** (recommandé), **Maximum** (plus de qualités testées, plus lent).
2. **Déposez un fichier** : image, audio, vidéo, texte ou binaire. Le type est détecté automatiquement ; `ffprobe` lit les métadonnées (dimensions, durée, canaux).
3. **Suivez la barre de progression** : elle indique l’étape en cours, le détail du codec et le temps écoulé. Elle reste vivante pendant les longs encodages.
4. **Comparez les résultats** dans l’onglet *Comparer* : taille, gain, MSE, MAE, PSNR, SNR et SSIM sont affichés directement, sans ouvrir les détails. Le classement donne la même information sous forme de tableau.
5. **Écoutez / visionnez** les variantes dans les lecteurs intégrés. Les aperçus vidéo sont transcodés en flux vers le navigateur, sans stocker de fichier intermédiaire.
6. **Téléchargez** le fichier compressé voulu, le rapport CSV ou l’archive ZIP depuis l’onglet d’export.

Le meilleur pipeline est choisi automatiquement : il maximise la réduction parmi ceux qui respectent le SSIM demandé. Les variantes sans gain sont écartées.

---

## Étapes visibles pendant l’analyse

| Étape affichée | Ce qui se passe | Pourquoi c’est utile |
|---|---|---|
| **Détection / Métadonnées** | Signature du fichier, puis lecture des caractéristiques avec `ffprobe`. | Le bon pipeline est choisi selon le type de média. |
| **Sans perte** | 7-Zip, XZ, Bzip2, Brotli, LZ4 sont essayés ; au-delà de 1 Mo, une pré-sélection sur un échantillon réduit le travail. | Garantit une reconstruction bit à bit identique, vérifiée par hash SHA-256. |
| **Audio** | La piste est décodée une seule fois, puis les codecs indépendants (Opus, WMA, AC-3, DTS, AMR) tournent avec 2 workers. Les débits vont du plus compressé au plus élevé et s’arrêtent au premier SSIM valide. | On obtient le plus petit fichier acceptable sans payer pour des essais inutiles. |
| **Sonde vidéo** | Pour les vidéos courtes, 2 extraits de 6 s sont assemblés ; pour les longues, ~32 s réparties sur toute la durée. Les codecs vidéo (VP9, H.265, VP8) sont sondés en parallèle (3 workers). | Les réglages CRF/résolution sont trouvés sans ré-encoder 20 fois la vidéo entière. |
| **Encodage complet** | Les 2 meilleurs codecs encodent la vidéo **entière** en parallèle (2 workers), avec un nombre de threads FFmpeg borné. | La compression porte bien sur toute la durée, pas sur un extrait. |
| **Finalisation** | Muxage vidéo + audio, vérification SSIM sur des images réparties, correction du CRF si besoin, puis aperçus et matrice des combinaisons. | Le fichier téléchargé respecte le seuil de qualité annoncé. |
| **Vérification** | Choix du meilleur pipeline et classement des techniques. | Le résultat affiché correspond aux métriques mesurées. |

Deux invariances sont importantes pour l’utilisateur : la vidéo est toujours encodée en entier, et un résultat sans perte n’est accepté que si le hash du fichier reconstruit est identique à l’original.

---

## Lire les résultats

- **Réduction** : pourcentage gagné par rapport à la taille d’origine. L’objectif porte sur le fichier final, audio compris.
- **SSIM** : similarité structurelle. Un résultat avec perte est accepté à partir de 0,95 ; un résultat sans perte vaut 1.
- **MSE / MAE / PSNR / SNR** : mesures d’erreur complémentaires, affichées au premier plan pour expliquer le classement.
- **Vert / rouge** : l’objectif de réduction et le seuil SSIM sont-ils respectés ?
- **Notes d’analyse** : elles expliquent les choix faits automatiquement (ex. « Opus 32 kb/s mono », « sonde mutualisée sur 2 extraits », « encodage complet limité aux 2 meilleurs codecs »).

Les onglets *Comparer* et *Classement* montrent ces métriques sans détour. Les détails du pipeline restent accessibles dans les expanders pour qui veut voir les commandes et réglages exacts.

---

## Preuves — captures d’écran

Galerie des **meilleurs pipelines** obtenus sur les fichiers testés. Chaque capture montre le comparateur : réduction, SSIM et classement des techniques. Les visuels sont dimensionnés selon leur résolution : environ 620 px en paire, et en pleine largeur pour la capture JPEG la plus haute.

### Images

| <img src="docs/screenshots/image_tif_best.png" width="620" alt="Meilleur pipeline sur l’image TIFF"> | <img src="docs/screenshots/image_jpg_best.png" width="560" alt="Meilleur pipeline sur l’image JPEG"> |
|---|---|
| <p><b>TIFF — 1366 × 768</b><br><em>Comparateur : pipeline retenu, gain et SSIM pour l’image `.tif`.</em></p> | <p><b>JPEG — 1206 × 747</b><br><em>Comparateur : pipeline retenu, gain et SSIM pour l’image `.jpg`.</em></p> |

<div align="center">
  <img src="docs/screenshots/image_jpg_large_best.png" width="760" alt="Meilleur pipeline sur un JPEG volumineux">
  <p><em>JPEG volumineux — 905 × 760 : vue pleine largeur pour lire le tableau des métriques.</em></p>
</div>

### Vidéos

| <img src="docs/screenshots/video_mp4_small_best.png" width="620" alt="Meilleur pipeline sur une vidéo MP4 légère"> | <img src="docs/screenshots/video_mp4_large_best.png" width="620" alt="Meilleur pipeline sur une vidéo MP4 volumineuse"> |
|---|---|
| <p><b>MP4 &lt; 10 Mo — 1366 × 768</b><br><em>Comparateur : réduction, SSIM vidéo/audio et export.</em></p> | <p><b>MP4 &gt; 80 Mo — 1350 × 766</b><br><em>Comparateur : même lecture pour un fichier volumineux.</em></p> |

### Audio

<div align="center">
  <img src="docs/screenshots/audio_wav_best.png" width="760" alt="Meilleur pipeline sur un fichier WAV de ~29 Mo">
  <p><em>WAV — 1366 × 768 : comparateur avec le codec retenu, le gain et le SSIM mesurés sur ~29 Mo.</em></p>
</div>

---

## Techniques testées

| Média | Avec perte | Sans perte | Particularité |
|---|---|---|---|
| **Image** | AVIF, JPEG XL, PNG-8, DjVu | 7-Zip, XZ, Bzip2, Brotli, LZ4 | recherche sur mosaïque à pleine résolution, puis vérification sur l’image entière |
| **Audio** | Opus, WMA, AC-3, DTS, AMR | 5 codecs génériques | débits croissants, arrêt au premier SSIM valide, métriques sur toute la durée |
| **Vidéo** | VP9, H.265/HEVC, VP8 | archive exacte si ≤ 20 Mo | sonde courte, encodage intégral, vérification répartie, muxage audio |
| **Texte / binaire** | — | 5 codecs + 6 chaînes composées | pré-sélection sur échantillon, hash partagé |

Au total : **17 techniques**. Les bibliothèques absentes sont signalées dans les notes ; les autres pipelines continuent de fonctionner.

---

## Architecture

`defi2.py` reste volontairement minimal pour conserver la commande `streamlit run defi2.py`. Le moteur est découpé en couches sans cycle :

```text
defi_algo_compression/
├── defi2.py            # point d’entrée Streamlit
├── benchmark.py        # protocole de mesure reproductible
├── requirements.txt
├── compression/
│   ├── config.py       # constantes, 17 techniques, dépendances optionnelles
│   ├── models.py       # MediaInfo, PipelineResult, AnalysisReport, ProgressTracker
│   ├── utils.py        # sous-processus, hash, ffprobe, exécution bornée en parallèle
│   ├── metrics.py      # SSIM, MSE/PSNR/SNR, images vidéo, aperçus en flux
│   ├── lossless.py     # 5 codecs + 6 chaînes composées
│   ├── image.py        # AVIF, JPEG XL, PNG-8, DjVu
│   ├── audio.py        # Opus, WMA, AC-3, DTS, AMR
│   ├── video.py        # sonde, encodeurs, muxage, pipelines vidéo
│   └── analysis.py     # orchestration et cache du rapport
└── ui/
    ├── theme.py        # CSS et helpers HTML
    ├── progress.py     # carte de progression
    ├── components.py   # tableaux, métriques, lecteurs, comparateur, onglets
    └── app.py          # sidebar, upload, barre de progression
```

Le rapport est mis en cache avec `st.cache_data`. Le paramètre de progression est exclu du hash : un résultat déjà calculé ne réaffiche pas une barre à 0 %.

---

## Complexité algorithmique

Notation : `N` = octets, `P` = pixels, `D` = durée, `C` = codecs, `S` = échantillons de sonde.

| Étape | Temps | Mémoire | Explication |
|---|---|---|---|
| Chaînes sans perte | `O(C·N)`, `C ≤ 11` | `O(N)` par chaîne | pré-sélection sur 256 Ko au-delà de 1 Mo |
| Image | `O(K·P)`, `K ≈ 10` | `O(P)` | référence préparée une seule fois, réutilisée pour tous les candidats |
| Audio | `O(K·D)` | `O(D)` PCM | référence décodée une fois, débits croissants |
| Vidéo — sonde | `O(C·S)` | `O(S)` | indépendant de la durée totale |
| Vidéo — finalisation | `O(D)` | `O(D)` | encodage intégral + vérification répartie |
| Rapport + cache | — | `O(N + R·ΣS_i)` | exports ZIP/CSV |

La recherche vidéo est donc sous-linéaire en durée : seul l’encodage final dépend de `D`. Les comparaisons SSIM utilisent des images ≤ 640 px en `float32`, et les hash sont calculés par blocs de 1 Mo via une `memoryview`.

---

## Benchmarks

Mesures locales (Streamlit 1.67, Python 3.13, ffmpeg système). Le temps varie avec le CPU et le cache disque : ces chiffres servent de repères, pas de garanties.

| Fixture | Mode | Avant | Après | Résultat obtenu |
|---|---|---:|---:|---|
| Texte répétitif 2,2 Mo | Équilibré | 3,77 s | **1,10 s** | −99,99 %, SSIM 1 |
| Vidéo 4 s (695 Ko) | Rapide | 14,8 s | **11,1 s** | −85,51 %, SSIM 0,958 |
| Vidéo 23 s, 720×1280 (3,0 Mo) | Équilibré | 220,1 s | **130,5 s** | **−72,62 %**, SSIM 0,9524 |
| Vidéo 180 s (26 Mo) | Équilibré | 158 s | **147 s** | −79,48 %, SSIM 0,981 |

La vidéo de 23 s est le cas qui motivait les optimisations : le meilleur résultat est **H.265/HEVC + Opus 32 kb/s mono**. L’ancien pipeline plafonnait à −66,6 % avec Opus 64 kb/s mono et passait 220 s à encoder toute la vidéo à chaque essai.

Pour rejouer les mesures, placez vos propres fichiers dans un dossier `fixtures/` à la racine du projet, puis :

```bash
python benchmark.py --fixtures ./fixtures \
  --modes Rapide Équilibré \
  --out benchmark_results.csv
```

Pour comparer avec une version antérieure, ajoutez `--baseline ./baseline/defi2.py` si vous avez conservé cette version localement.

Le CSV contient temps, pic RSS, nombre de résultats, meilleur pipeline, réduction et SSIM. Lancez une mesure par process pour comparer les pics RSS sous Linux.

---

## Limites & FAQ

- **Pourquoi encore ~2 minutes sur une vidéo de 3 minutes ?** L’encodage intégral est `O(D)` et domine. La recherche ne coûte plus que quelques secondes ; le muxage et les vérifications complètent le temps.
- **Pourquoi le meilleur gain n’est-il pas toujours atteint ?** Le SSIM minimum est un seuil dur. Si aucun codec ne respecte le couple réduction/qualité, l’application l’indique dans les notes plutôt que de tricher sur la qualité.
- **Pourquoi limiter les combos sans perte à 6 Mo ?** Au-delà, 17 compressions/décompressions apportent un gain marginal ; la pré-sélection prend le relais.
- **`scikit-image` est-il nécessaire ?** Non. Le SSIM critique est calculé avec NumPy/SciPy ; la bibliothèque reste optionnelle.
- **Quels formats ne sont pas pris en charge ?** Les PDF, notamment. Les autres types sont traités comme binaire.
- **Quelle est la limite d’upload ?** 1 Go (1024 Mo), défini à la fois dans `.streamlit/config.toml` (`server.maxUploadSize = 1024`) et dans `MAX_UPLOAD_MB`. Pour aller plus loin, augmentez les deux valeurs — et prévoyez la mémoire correspondante, car le fichier est chargé en RAM pendant l’analyse.

---

<div align="center">

Si ce projet vous aide à comprendre la compression, une étoile aide d’autres personnes à le découvrir.

Construit pour expérimenter, mesurer et expliquer la compression — pas seulement pour afficher un pourcentage.

</div>
