# %%

import pandas as pd

df = pd.read_excel('Data/dados_frutas.xlsx')
print(df.head())

# %%

from sklearn import tree 

arvore = tree.DecisionTreeClassifier(random_state=42)

# %%

y = df['Fruta'] # Resposta

caracteristica = ["Arredondada", "Suculenta", "Vermelha", "Doce"]
x = df[caracteristica] # Características

# %%
# Ensinando a máquina

arvore.fit(x, y)

# %%

print(arvore.predict([[1, 0, 1, 0]]))

# %%
# Desenhando a árvore

import matplotlib.pyplot as plt

plt.figure(dpi=200)

tree.plot_tree(arvore, 
                feature_names=caracteristica, 
                class_names=arvore.classes_, # Pesquisar significado depois
                filled=True)

# plt.show() # Abre uma imagem da Árvore feita pela máquina

# %%

# Outra forma de ver a árvore (probabilidade)

probabilidade = arvore.predict_proba([[1, 1, 1, 1]])[0]

print(pd.Series(probabilidade, index=arvore.classes_))