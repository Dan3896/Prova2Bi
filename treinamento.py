import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report
import pickle

# 1. Carregamento dos dados
# O delimitador do seu arquivo é ';' conforme analisado
df = pd.read_csv('default_of_credit_card_clients.csv', sep=';')

# Separar os atributos (X) do alvo (y) e remover o ID (não é preditivo)
X = df.drop(columns=['ID', 'default payment next month'])
y = df['default payment next month']

# 2. Divisão em Treino e Teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# 3. Construção do Pipeline de Pré-processamento
# Identificar colunas numéricas e categóricas
categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
numeric_cols = [col for col in X.columns if col not in categorical_cols]

# Criar os transformadores (Padronização para números, OneHot para texto)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# 4. Instanciar os Modelos para Competição
modelos = {
    "Regressão Logística": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

melhor_modelo = None
melhor_auc = 0
melhor_nome = ""

print("=== INICIANDO TREINAMENTO E SELEÇÃO DE MODELOS ===\n")

# 5. Treinar e Avaliar cada modelo
for nome, classificador in modelos.items():
    # Criar o pipeline completo: Pré-processamento + Modelo
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classificador)
    ])
    
    # Treinar
    pipeline.fit(X_train, y_train)
    
    # Prever probabilidades (predict_proba) para calcular o AUC
    # pegamos a coluna [:, 1] que é a probabilidade de ser inadimplente (classe 1)
    probs_teste = pipeline.predict_proba(X_test)[:, 1]
    
    # O ROC AUC é a melhor métrica para avaliar risco e probabilidade
    auc = roc_auc_score(y_test, probs_teste)
    print(f"Modelo: {nome} | ROC-AUC Score: {auc:.4f}")
    
    # Guardar o melhor modelo
    if auc > melhor_auc:
        melhor_auc = auc
        melhor_modelo = pipeline
        melhor_nome = nome

print(f"\n🏆 Melhor modelo selecionado: {melhor_nome} (AUC: {melhor_auc:.4f})")
print("\nRelatório detalhado do vencedor:")
predicoes_finais = melhor_modelo.predict(X_test)
print(classification_report(y_test, predicoes_finais))

# 6. Salvar o pipeline completo do melhor modelo para Produção
pickle.dump(melhor_modelo, open('modelo_risco_agoravai.pkl', 'wb'))
print("\n✅ Pipeline do melhor modelo salvo como 'modelo_risco_agoravai.pkl'")