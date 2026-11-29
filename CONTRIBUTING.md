# Contribuer à CodecScope

Merci de vouloir améliorer le projet ! Ce guide est volontairement court : pour le détail des fonctionnalités, voir le [README.md](README.md).

## Prérequis

- Python ≥ 3.10
- `ffmpeg` et `ffprobe` installés et accessibles dans le `PATH`

## Mise en route

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run defi2.py
```

## Signaler un bug ou proposer une idée

Ouvrez une issue en précisant :

- votre système et votre version de Python ;
- la version de `ffmpeg` (`ffmpeg -version`) ;
- le type et la taille du fichier testé, ainsi que le mode utilisé ;
- le comportement attendu et le comportement observé ;
- une capture ou le message d’erreur si possible.

## Proposer une modification

1. Fork le dépôt et créez une branche dédiée : `fix/...` ou `feat/...`.
2. Faites des commits clairs et ciblés.
3. Ouvrez une PR liée à l’issue correspondante en décrivant ce qui change et comment vous avez vérifié.

## Organisation du code

- `compression/` : moteur d’analyse et codecs ;
- `ui/` : interface Streamlit ;
- `compression/config.py` : constantes et liste des techniques.

## À respecter

- une reconstruction sans perte n’est acceptée que si le hash SHA-256 est identique à l’original ;
- la vidéo est toujours encodée en entier ;
- une dépendance optionnelle absente ne doit pas empêcher les autres pipelines de fonctionner ;
- ne pas commiter `__pycache__/`, les fixtures ni les CSV de benchmark.

## Licence

En contribuant, vous acceptez que votre contribution soit distribuée sous licence MIT (voir [LICENSE](LICENSE)).
