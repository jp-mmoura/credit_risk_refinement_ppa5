# 📊 Credit Risk — Threshold Optimization & Business Cost Analysis

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-gradient%20boosting-yellow?logo=yandex&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-hyperparameter%20optimization-6C2DC7?logo=optuna&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-explainability-009688)
![License](https://img.shields.io/badge/license-MIT-green)

## Sobre o projeto

Este repositório apresenta o **refinamento de um modelo de classificação de risco de crédito** construído com CatBoost e otimizado via Optuna.

O ponto de partida é um problema real e comum em modelos de crédito: após a otimização de hiperparâmetros, o modelo ficou excessivamente conservador — muito preciso ao sinalizar inadimplentes, mas deixando passar mais clientes de risco do que o baseline.

O refinamento resolve esse trade-off com uma abordagem orientada a negócio: em vez de aceitar o threshold padrão de 0,50, o notebook implementa uma **análise sistemática de threshold com custo financeiro explícito**, permitindo escolher o ponto de corte mais adequado à estratégia da instituição.

---

## O problema motivador

| Modelo | Recall | Precision | Falsos Negativos |
|---|---:|---:|---:|
| CatBoost baseline | 0.787 | 0.862 | 302 |
| CatBoost + Optuna (th=0.50) | 0.741 | 0.977 | 368 |

O modelo otimizado gerou **66 inadimplentes aprovados a mais** do que o baseline ao usar threshold padrão. Este notebook investiga e resolve esse problema.

---

## O que o notebook cobre

- Retreino reprodutível do baseline e do modelo CatBoost + Optuna
- Análise de threshold com grade fina (0.05 a 0.75, passo 0.025)
- Visualização de Precision, Recall, F1, F2, MCC e Balanced Accuracy por threshold
- **Modelagem de custo financeiro por threshold** — incorpora o custo assimétrico entre Falsos Negativos (inadimplentes aprovados) e Falsos Positivos (bons clientes negados)
- Análise de sensibilidade da função de custo (e se o FN for 2× mais caro?)
- Seleção do threshold por três critérios: custo mínimo, F2 máximo e MCC máximo
- Comparativo de 5 cenários com matrizes de confusão, curvas ROC e Precision-Recall
- Curvas de ganhos acumulados e lift por decil de risco
- Importância de variáveis (CatBoost nativo) e SHAP values
- Exportação das predições com múltiplos thresholds em colunas separadas

---

## Estrutura do repositório

```
.
├── credit_risk_refinamento_threshold.ipynb   # Notebook principal
├── credit_risk_dataset.csv                   # Dataset (32.581 registros, 12 variáveis)
└── README.md
```

---

## Dataset

O dataset `credit_risk_dataset.csv` contém registros de concessão de crédito com as seguintes variáveis:

| Variável | Tipo | Descrição |
|---|---|---|
| `person_age` | Numérica | Idade do solicitante |
| `person_income` | Numérica | Renda anual |
| `person_home_ownership` | Categórica | Situação de moradia |
| `person_emp_length` | Numérica | Tempo de emprego (anos) |
| `loan_intent` | Categórica | Finalidade do empréstimo |
| `loan_grade` | Categórica | Grade do empréstimo |
| `loan_amnt` | Numérica | Valor do empréstimo |
| `loan_int_rate` | Numérica | Taxa de juros |
| `loan_percent_income` | Numérica | Empréstimo como % da renda |
| `cb_person_default_on_file` | Categórica | Histórico de inadimplência |
| `cb_person_cred_hist_length` | Numérica | Tempo de histórico de crédito |
| `loan_status` | **Alvo** | 0 = adimplente / 1 = inadimplente |

Distribuição: ~78% adimplentes / ~22% inadimplentes.

---

## Como executar

### Google Colab (recomendado)

1. Faça o upload do notebook e do CSV no Colab
2. Execute a célula de instalação de dependências (já incluída)
3. Rode todas as células em sequência

### Localmente

```bash
pip install catboost optuna shap scikit-learn pandas numpy matplotlib seaborn
jupyter notebook credit_risk_refinamento_threshold.ipynb
```

---

## Resultados-chave

O ajuste de threshold demonstrou que é possível **recuperar o recall do baseline mantendo a qualidade probabilística** conquistada pela otimização com Optuna. O threshold ótimo tende a ser inferior a 0,50 em contextos de crédito, pois o custo de um inadimplente aprovado (Falso Negativo) é tipicamente muito maior do que o custo de um bom cliente negado (Falso Positivo).

A escolha do threshold ideal depende da política de risco da instituição e deve ser guiada por uma matriz de custo com dados reais da operação.

---

## Próximos passos sugeridos

- Calibração probabilística com `CalibratedClassifierCV`
- Validação temporal (backtesting em janelas de tempo)
- Monitoramento de PSI e KS em produção
- Score cards por faixa de risco para uso operacional
- Análise de fairness por grupo demográfico

---

## Tecnologias utilizadas

- **CatBoost** — gradient boosting com suporte nativo a variáveis categóricas
- **Optuna** — otimização bayesiana de hiperparâmetros
- **SHAP** — explicabilidade local e global do modelo
- **scikit-learn** — métricas, splits e validação cruzada
- **pandas / numpy / matplotlib / seaborn** — análise e visualização
