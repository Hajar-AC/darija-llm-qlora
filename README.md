# Darija LLM : fine-tuning QLoRA d'un petit modèle en darija marocaine

Adaptation de `Qwen2.5-1.5B-Instruct` à la darija sur un GPU portable de 8 Go (RTX 3070),
avec évaluation avant et après sur des exemples jamais vus à l'entraînement, et une démo Gradio.

## Résultats
| Mesure | Modèle de base | Après QLoRA |
|---|---|---|
| Perplexité (plus bas = mieux) | 14,63 | **5,16** |
| chrF | 15,07 | **22,60** |
| BLEU | 2,41 | **5,97** |

Perplexité calculée sur 500 exemples de test, chrF et BLEU sur 200.

Entraînement : 18 696 exemples, 1 époque, 1 169 étapes, 3 h 36, 6,5 Go de VRAM au maximum,
1,18 % des paramètres entraînés (LoRA, r = 16). Perte de validation : de 1,734 à 1,466.

## Exemples de la démo
| Question | Base | Après | Verdict |
|---|---|---|---|
| ترجم للإنجليزية: فين كاينة المحطة؟ | réponse en chinois | Where is the station? | correct |
| ترجم للدارجة: I want to drink water. | phrase incorrecte | بغيت نشرب ماء. | correct |
| salam, labas 3lik? | réponse en malais | salutation en darija | en darija, formulation maladroite |
| كيفاش نوجد أتاي مغربي؟ | refus en arabe standard | réponse en darija | **faux** : informations inventées |

## Limites
- Le modèle écrit bien plus en darija, mais **invente des faits** : ne pas l'utiliser pour s'informer.
- Les scores restent modestes. Les scores par direction de traduction reposent sur 4 à 10 exemples.
- chrF et BLEU ne mesurent pas la véracité. Pas encore d'évaluation humaine.
- Les réponses de la démo sont coupées à 128 tokens.

## Installation (Windows, CMD)
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python check_env.py
```

## Reproduire
```bat
python -m unittest discover tests
python prepare_data.py
python evaluate.py
python train.py
python evaluate.py --adapter outputs\adapter
python compare.py
python app.py
```
`python train.py --quick` fait un essai de 20 étapes ; `--resume` reprend un entraînement interrompu.
L'adaptateur entraîné n'est pas inclus dans le dépôt.

## Données et licences
[Darija-SFT-Mixture](https://huggingface.co/datasets/MBZUAI-Paris/Darija-SFT-Mixture) (MBZUAI-Paris).
Les licences varient selon les sous-jeux et certaines sont **non commerciales**.
Les données et les sorties d'évaluation ne sont pas republiées ici.

## Pistes
Plus d'exemples et d'époques, modèle plus grand, évaluation humaine, recherche documentaire (RAG)
pour limiter les réponses inventées.
