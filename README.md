# IA avancée

Travaux pratiques du module d'IA avancée (ING-5) : évaluation de modèles, méthodes ensemblistes, réseaux de neurones denses, convolutifs et récurrents, vision par ordinateur.

Travaux réalisés pendant mon cursus d'ingénieur à ESIEE-IT (spécialité IA et Données de Santé). Les énoncés des enseignants ont été retirés des notebooks : il reste mon code, les résultats et mes analyses.

## Contenu

| Dossier | Sujet | Techniques |
|---|---|---|
| `tp1-evaluation-modeles` | Évaluer et améliorer un modèle | Régression logistique, MLP, biais et variance, courbes d'apprentissage, bagging |
| `tp2-ensembles-xgboost` | Modèles classiques et ensembles sur Titanic | Encodage des variables, arbre de décision, GridSearchCV, XGBoost, clustering et score de silhouette |
| `tp3-mlp-cnn` | Réseaux denses et convolutifs avec Keras | Dropout, BatchNormalization, ModelCheckpoint, ReduceLROnPlateau |
| `tp4-rnn-lstm` | Réseaux récurrents | Prévision de séries temporelles (sinus, Mackey-Glass) à un pas et en récursif ; analyse de sentiment sur IMDB avec Embedding, LSTM et LSTM bidirectionnel |
| `tp5-vision` | Vision par ordinateur | Transfer learning, segmentation avec U-Net, suivi d'objet KCF et CSRT évalué par IoU, détection et appariement de points clés |

## Lancer les notebooks

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

## Données

Seul le jeu Titanic (Kaggle) est inclus. Les autres jeux ne sont pas redistribués ici :

- les tableaux `X.npy` et `y.npy` fournis en cours (TP1, TP3, TP4, TP5) ;
- IMDB (critiques de films) ;
- Weizmann Horses (segmentation) ;
- la séquence Car4 de l'Object Tracking Benchmark.

Les notebooks conservent leurs sorties, ce qui permet de lire les résultats sans les relancer.
