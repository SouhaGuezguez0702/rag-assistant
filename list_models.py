"""Affiche les modeles Groq disponibles avec votre cle. Usage : py list_models.py"""
from groq import Groq

from src.config import GROQ_API_KEY

for model in sorted(Groq(api_key=GROQ_API_KEY).models.list().data, key=lambda m: m.id):
    print(model.id)
