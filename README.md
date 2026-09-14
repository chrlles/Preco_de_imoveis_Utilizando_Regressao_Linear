# 🏠 Preço de Imóveis Utilizando Regressão Linear

Projeto de análise e modelagem estatística para estimar o preço de venda de imóveis a partir de suas características, utilizando **Regressão Linear**.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chrlles/Preco_de_imoveis_Utilizando_Regressao_Linear/blob/main/Pre%C3%A7os_de_Im%C3%B3veis_Utilizando_Regress%C3%A3o_Linear.ipynb)

## 📌 Objetivo

Este projeto busca responder três perguntas principais:

1. **Quais fatores influenciam no preço de uma casa?**
2. **Qual fator é mais relevante para explicar esse preço?**
3. **Como precificar um imóvel novo a partir dessas características?**

Para isso, foi utilizada uma base de dados simplificada, inspirada na competição [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) do Kaggle.

## 🗂️ Base de dados

O dataset contém características de imóveis e seu respectivo preço de venda, incluindo:

| Variável | Descrição |
|---|---|
| `area_primeiro_andar` | Área do primeiro andar (m²) |
| `existe_segundo_andar` | Indica se o imóvel possui segundo andar (0/1) |
| `area_segundo_andar` | Área do segundo andar (m²) |
| `quantidade_banheiros` | Número de banheiros |
| `capacidade_carros_garagem` | Capacidade da garagem (nº de carros) |
| `qualidade_da_cozinha_Excelente` | Indica se a cozinha é classificada como "Excelente" (0/1) |
| `preco_de_venda` | **Variável alvo** — preço de venda do imóvel |

## 🔍 Metodologia

O projeto foi dividido em 5 etapas:

### 1. Ajustando uma reta
Análise exploratória inicial: leitura dos dados, matriz de correlação (mapa de calor) e visualização da relação entre `área do primeiro andar` e `preço de venda`.

**Correlação com o preço de venda:**

| Fator | Correlação |
|---|---|
| `capacidade_carros_garagem` | 0.64 |
| `area_primeiro_andar` | 0.62 |
| `quantidade_banheiros` | 0.56 |
| `qualidade_da_cozinha_Excelente` | 0.50 |
| `area_segundo_andar` | 0.31 |
| `existe_segundo_andar` | 0.14 |

A área do primeiro andar tem correlação positiva moderadamente forte (0.62) com o preço — ou seja, quanto maior a área, maior tende a ser o preço.

### 2. Explicando a reta
Separação dos dados em **treino (70%)** e **teste (30%)**, e ajuste de um primeiro modelo (`modelo_0`) usando apenas `area_primeiro_andar` como variável explicativa via `statsmodels.formula.api.ols`.

- **Intercepto:** R$ 145.196,40
- **Coeficiente da área:** R$ 6.833,97 por m² adicionado
- **R² (treino):** 0.377
- **R² (teste):** 0.385

Ou seja, sozinha, a área do primeiro andar explica cerca de **37%** da variação no preço das casas — um bom começo, mas insuficiente.

### 3. Adicionando outras características
Foram testados três modelos múltiplos, incluindo mais variáveis explicativas:

| Modelo | Variáveis incluídas | R² |
|---|---|---|
| `modelo_1` (saturado) | Todas as variáveis | 0.741 |
| `modelo_2` | Sem `area_segundo_andar` | 0.708 |
| `modelo_3` | Sem `area_segundo_andar` e sem `capacidade_carros_garagem` | 0.651 |

### 4. Escolhendo o melhor modelo
Apesar de o `modelo_1` (saturado) ter o maior R², ele apresenta **indícios de multicolinearidade** (nota de rodapé no resumo do `statsmodels`), assim como o `modelo_2`. Isso significa que algumas variáveis explicativas estão correlacionadas entre si, dificultando isolar o efeito real de cada uma sobre o preço.

Um sintoma concreto disso: no modelo saturado, a variável `existe_segundo_andar` aparece com efeito **negativo** — o que não faz sentido prático, e é sinal de confundimento entre `existe_segundo_andar` e `area_segundo_andar`.

➡️ **Modelo escolhido: `modelo_3`**, por não apresentar indícios de multicolinearidade e manter coeficientes estáveis e interpretáveis, mesmo tendo R² menor que os demais.

- **R² (treino):** 0.651
- **R² (teste):** 0.643

### 5. Investigando o modelo

**Multicolinearidade (VIF):** o *Variance Inflation Factor* foi calculado para confirmar os indícios encontrados no resumo do modelo. Valores de VIF muito altos (>10) indicam que uma variável é redundante em relação às demais — isso reforçou a decisão de remover `area_segundo_andar` e `capacidade_carros_garagem` do modelo final.

**Análise de resíduos:** os resíduos do `modelo_3` foram plotados contra os valores previstos para verificar se o modelo comete erros sistemáticos.

![Resíduos x Previsão do modelo_3](imagens/residuos_x_previsao.png)

Os resíduos se distribuem de forma razoavelmente aleatória ao redor de zero, sem um padrão claro — o que é um bom sinal. Observa-se, porém, uma leve tendência de maior dispersão dos resíduos para imóveis de maior valor previsto (indício de heterocedasticidade), algo a se investigar em versões futuras do modelo.

## 🏷️ Precificando um imóvel novo

Com o `modelo_3` treinado, é possível estimar o preço de um imóvel novo informando suas características:

```python
novo_imovel = pd.DataFrame({
    'const': [1],
    'area_primeiro_andar': [120],
    'existe_segundo_andar': [1],
    'quantidade_banheiros': [2],
    'qualidade_da_cozinha_Excelente': [0]
})

preco_estimado = modelo_3.predict(novo_imovel)[0]
```

O mesmo processo pode ser aplicado a um lote de várias casas de uma vez, lendo um arquivo `.csv` com as características de cada imóvel e aplicando `modelo_3.predict()`.

## 🛠️ Tecnologias utilizadas

- **Python**
- `pandas` — manipulação de dados
- `numpy` — operações numéricas
- `matplotlib` / `seaborn` / `plotly` — visualização de dados
- `statsmodels` — ajuste dos modelos de regressão (OLS) e cálculo de VIF
- `scikit-learn` — divisão treino/teste e métrica R²

## ▶️ Como executar

1. Clone este repositório:
   ```bash
   git clone https://github.com/chrlles/Preco_de_imoveis_Utilizando_Regressao_Linear.git
   ```
2. Instale as dependências:
   ```bash
   pip install pandas numpy matplotlib seaborn plotly statsmodels scikit-learn
   ```
3. Abra o notebook `Preços_de_Imóveis_Utilizando_Regressão_Linear.ipynb` no Jupyter, VS Code ou [Google Colab](https://colab.research.google.com/github/chrlles/Preco_de_imoveis_Utilizando_Regressao_Linear/blob/main/Pre%C3%A7os_de_Im%C3%B3veis_Utilizando_Regress%C3%A3o_Linear.ipynb) e execute as células em ordem.

## 📁 Estrutura do repositório

```
├── Preços_de_Imóveis_Utilizando_Regressão_Linear.ipynb   # Notebook principal
├── Preços_de_casas.csv                                    # Base de dados de treino/teste
├── Novas_casas.csv                                         # Imóveis novos a precificar
├── imagens/
│   └── residuos_x_previsao.png                             # Gráfico de resíduos do modelo final
└── README.md
```

## 📈 Principais aprendizados

- Um único fator (área) explica apenas parte do preço — modelos múltiplos capturam melhor a realidade, mas exigem cuidado.
- **R² alto não é sinônimo de bom modelo**: é preciso verificar multicolinearidade e a coerência dos coeficientes antes de confiar nas conclusões.
- A análise de resíduos é essencial para validar se o modelo está fazendo previsões consistentes, e não só para "bater a métrica".

## 📄 Licença

Defina aqui a licença do seu projeto (ex: MIT, GPL-3.0) — ou remova esta seção caso não se aplique.
  
