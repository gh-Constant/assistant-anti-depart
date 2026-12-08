import json

from llm import MODELE, REGLAGES, client, texte
from mes_outils import OUTIL_PREDIRE, predire_risque

messages = [{"role": "user", "content": "Le client 6230-BSUXY risque-t-il de partir ?"}]

reponse = client.beta.messages.create(model=MODELE, **REGLAGES, tools=[OUTIL_PREDIRE], messages=messages)
print("stop_reason :", reponse.stop_reason)
print("blocs :", [bloc.type for bloc in reponse.content])
appel = next(bloc for bloc in reponse.content if bloc.type == "tool_use")
print("demande :", appel.name, appel.input)

resultat = predire_risque(**appel.input)
print("résultat :", resultat)

messages.append({"role": "assistant", "content": reponse.content})
messages.append({"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": appel.id, "content": json.dumps(resultat, ensure_ascii=False)},
]})
print("user      :", messages[0]["content"])
print("assistant :", [bloc.type for bloc in messages[1]["content"]])
print("user      :", messages[2]["content"])

reponse = client.beta.messages.create(model=MODELE, **REGLAGES, tools=[OUTIL_PREDIRE], messages=messages)
print(texte(reponse))
