# -*- coding: utf-8 -*-
"""
Created on Thu Sep  3 11:38:31 2026

@author: PC
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier



path = 'C:/Users/PC/OneDrive/Escritorio/programacion/proyectos'
titanic = pd.read_csv(path + '/Titanic-Dataset.csv')

#%% Cosas a hacer:
    
#- Limpiar NaN :)
#- Influyó en la supervivencia el viajar solo? O si viajabas con esposa/s y/o hijos/as tenias más chance?
#- Demografia dentro del barco a) edad y sexo por clase (niños, adolescentes, adultos, adulto mayores)
#- Cuántos sobrevivieron? a) sexo b) clase c) edad
#- Quienes fueron los que mas pagaron? a) sobrevivieron? 
#- Influyó la edad y/o el sexo de aquellos que sobrevivieron?
#- Crear modelo predictivo que sea capaz de predecir si alguien sobreviviria o no

#%% Funciones Generales

def graf_barras(X,Y,titulo,xlabel,ylabel):
    plt.figure(figsize=(9,5))
    
    sns.barplot(data=titanic,x=X,y=Y,palette='Blues_d',edgecolor='black')

    plt.title(titulo,weight='bold')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.show()
    
def graf_countplot(X, titulo, xlabel, ylabel, xticklabels, hue, tit_hue, label_hue):
    plt.figure(figsize=(9, 5))
    sns.set_theme(style='whitegrid')
    
    if hue is not None and hue != '':
        ax = sns.countplot(data=titanic,x=X,edgecolor='black',palette='Set2',hue = hue)
        plt.legend(title=tit_hue, labels=label_hue)
    else:
        ax = sns.countplot(data=titanic,x=X,edgecolor='black',palette='Set2')
        

    plt.title(titulo,fontsize=14,weight='bold')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    
    if xticklabels != []:
        ax.set_xticklabels(xticklabels)
    
    

    plt.show()
    
    
    
#%% Limpieza de NaN
print(titanic.isna().sum())
#Observo que hay 177 filas donde "Age" es un valor nulo. Esto se puede deber a la falta de registro. Por lo que, para cada valor NaN se asignará un 0 (cero)

titanic['Age'] = titanic['Age'].fillna(-1)

#Al tener pocos datos de 'Cabin', no trabajaré sobre esa columna.

#print(titanic[titanic['Embarked'].isna()]) #Solo hay dos...

#%% Distribución de Pasajeros por Clase
# Voy a desglosar cada clase 

graf_countplot('Pclass','Distribución de Pasajeros por Clase','Clase','Cantidad de Pasajeros', ['Primera Clase','Segunda Clase','Tercera Clase'],None,None,None)

#La tercera clase tenia mas del doble de pasajeros que las otras dos, mientras que la primera supera por poco a la segunda. Analizamos los precios de cada pasaje

#%% Análisis de Precio

clase_1 = titanic[titanic['Pclass'] == 1]
clase_2 = titanic[titanic['Pclass'] == 2]
clase_3 = titanic[titanic['Pclass'] == 3]

graf_barras('Pclass', 'Fare', 'Precio Promedio del Boleto Según Clase', 'Clase', 'Precio Promedio ($)')

media_boleto = titanic.groupby('Pclass')['Fare'].mean()
media = media_boleto.reset_index()

#Vemos que la diferencia de precio entre la clase 1 y las otras dos es notable. ¡Ni la suma del precio de las Clases 2 y 3 llegan a igualar al precio de la 1!

#%% Análisis de Edad

bins = [-1,0,10,18,60,90]
tags = ['Desconocido','Niño/a','Adolescente','Adulto','Adulto Mayor']

titanic['categoria_edad'] = pd.cut(titanic['Age'],bins=bins,labels=tags,right=True,include_lowest=True)
titanic['categoria_edad'] = titanic['categoria_edad'].fillna('Niño/a')

graf_countplot('categoria_edad', 'Cantidad de Pasajeros por Grupo Etario', 'Grupo Etario', 'Cantidad de Pasajeros', [],None,None,None)



#%% Distribución de Edad por Clases

g = sns.FacetGrid(data=titanic,col='Pclass',height=4,aspect=1)
g.map(sns.countplot,'categoria_edad',palette='Set2')

g.set_titles(col_template='Clase {col_name}')
g.set_axis_labels('Grupo Etario', 'Cantidad de Pasajeros')
g.fig.suptitle('Distribución de Edades Por Clase', weight = 'bold',y = 1.00,fontsize=12)

plt.show()

#%% Pasajero acompañado o no

titanic['Fam_size'] = 1 + titanic['SibSp'] + titanic['Parch']

titanic['viaja_solo'] = titanic['Fam_size'].apply(lambda x: 1 if x == 1 else 0)


#%% Ya analizada la composición de pasajeros, analizaremos el accidente y los sobrevivientes al mismo. ¿Hubo factores que garantizaron la supervivencia de algunos? 
#¿Tendrá algo que ver la clase? ¿La edad? ¿El sexo? 

#%%Grafico de sobrevivientes según su sexo
graf_countplot('Sex', 'Cantidad de Sobrevivientes por Sexo', 'Sexo', 'Cantidad de Pasajeros', ['Hombre','Mujer'], 'Survived', 'Sobrevivió', ['No','Si'])

#%%Grafico de sobrevivientes según su edad
graf_countplot('categoria_edad', 'Cantidad de Sobrevivientes por Edad', 'Edad', 'Cantidad de Pasajeros', [], 'Survived', 'Sobrevivió', ['No','Si'])

#%%Grafico de sobrevivientes según la clase

graf_countplot('Pclass', 'Cantidad de Sobrevivientes por Clase', 'Clase', 'Cantidad de Pasajeros', ['Clase 1', 'Clase 2', 'Clase 3'], 'Survived', 'Sobrevivió', ['No','Si'])

#%% Gráfico de sobrevivientes según acompañamiento

graf_countplot('viaja_solo', 'Supervivencia Según si Viajaba Solo o No', 'Estado de Acompañamiento', 'Cantidad de Pasajeros', ['Acompañado', 'Solo'], 
               'Survived', 'Sobrevivió', ['No','Si'])
#%% Gráfico de sobrevivientes según tarifa (¿Los que mas pagaron sobrevivieron?)

titanic_filtrado = titanic[titanic['Fare'] < 500]

plt.figure(figsize=(9, 5))
sns.boxplot(data=titanic_filtrado, x='Survived', y='Fare', palette='Set2')
plt.title('Relación entre la Tarifa Pagada y la Supervivencia', fontsize=14, weight='bold')
plt.xlabel('Sobrevivió (0 = No, 1 = Sí)')
plt.ylabel('Precio del Boleto ($)')
plt.show()

#%% Matriz de Correlación

col_numericas = titanic.select_dtypes(include=[np.number])
corr_matrix = col_numericas.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Matriz de Correlación ', fontsize=14, weight='bold')
plt.show()

#%% Modelo Predictivo
#Comparo modelos para hallar el más efectivo

df_modelo = titanic.copy()

df_modelo['Embarked'] = df_modelo['Embarked'].fillna(df_modelo['Embarked'].mode()[0])

datos = ['Pclass','Sex','Fare','Embarked','Fam_size','viaja_solo','categoria_edad']

X = pd.get_dummies(df_modelo[datos],columns=['Sex','Embarked','categoria_edad'],drop_first=True)
y = df_modelo['Survived']


modelos = {
    'Regresión Logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    'KNN (Vecinos Cercanos)': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    'Árbol de Decisión': DecisionTreeClassifier(max_depth=4, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
}

cv = StratifiedKFold(n_splits=5,shuffle=True,random_state = 42)
metricas = ['accuracy','precision','recall','f1']

res = []


for nombre, modelo in modelos.items():
    scores = cross_validate(modelo, X, y, cv=cv, scoring=metricas)
    res.append({
        'Modelo': nombre,
        'Accuracy': scores['test_accuracy'].mean(),
        'Precision': scores['test_precision'].mean(),
        'Recall': scores['test_recall'].mean(),
        'F1-Score': scores['test_f1'].mean()
    })

# Crear DataFrame ordenado por Accuracy
df_resultados = pd.DataFrame(res).sort_values(by='Accuracy', ascending=False)
print(df_resultados.to_string(index=False))
