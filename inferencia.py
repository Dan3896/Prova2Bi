import pandas as pd
import pickle

# 1. Carregar o modelo treinado
modelo_carregado = pickle.load(open('modelo_risco_agoravai.pkl', 'rb'))

# 2. Simular a entrada de dados de um NOVO cliente no Banco AgoraVai
# CORREÇÃO APLICADA: 'MARRIAGE' ajustado para 'Never Married' para bater com a base de treino
novo_cliente = pd.DataFrame([{
    'LIMIT_BAL': 50000,
    'SEX': 'M',
    'EDUCATION': 'Middle School ',
    'MARRIAGE': 'Never Married',  # <--- Valor exato da base de treinamento
    'AGE': 28,
    'PAY_0': 2, 'PAY_2': 2, 'PAY_3': 0, 'PAY_4': 0, 'PAY_5': 0, 'PAY_6': 0,
    'BILL_AMT1': 45000, 'BILL_AMT2': 46000, 'BILL_AMT3': 47000, 
    'BILL_AMT4': 48000, 'BILL_AMT5': 49000, 'BILL_AMT6': 50000,
    'PAY_AMT1': 2000, 'PAY_AMT2': 2000, 'PAY_AMT3': 1500, 
    'PAY_AMT4': 1000, 'PAY_AMT5': 1000, 'PAY_AMT6': 1000
}])

# 3. Módulo de Inferência: Usando o predict_proba
distribuicao_probabilidade = modelo_carregado.predict_proba(novo_cliente)

prob_pagador = distribuicao_probabilidade[0][0] * 100
prob_inadimplente = distribuicao_probabilidade[0][1] * 100

score_risco = prob_inadimplente
classificacao_final = modelo_carregado.predict(novo_cliente)[0]
status = "ALTO RISCO (INADIMPLENTE)" if classificacao_final == 1 else "BOM PAGADOR"

# 4. Apresentação dos Resultados
print("=== SISTEMA DE ANÁLISE DE CRÉDITO - BANCO AGORAVAI ===")
print("Analisando novo cliente...\n")
print(f"📊 Distribuição de Probabilidade:")
print(f"   -> Chance de Pagar em dia (Classe 0): {prob_pagador:.2f}%")
print(f"   -> Chance de Dar Calote  (Classe 1): {prob_inadimplente:.2f}%")
print("-" * 45)
print(f"🎯 SCORE DE RISCO DO CLIENTE: {score_risco:.2f} / 100")
print(f"🚦 DECISÃO DO SISTEMA: {status}")