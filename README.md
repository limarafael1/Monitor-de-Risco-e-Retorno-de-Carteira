# Monitor de Risco e Retorno de Carteira

Aplicação interativa desenvolvida em **Python** e **Streamlit** para análise quantitativa de risco histórico, diversificação e simulação estocástica de carteiras de ativos financeiros.

O projeto foi construído com foco em conceitos fundamentais de **Gestão de Risco, Finanças Quantitativas e Ciências Atuariais**, indo além do retorno acumulado simples para medir perda extrema (caudas pesadas), dependência entre ativos e projeções futuras sob incerteza.

---

## Principais Funcionalidades

* **Ingestão e Tratamento Automatizado (`data_loader.py`):** Coleta séries históricas de preços ajustados (dividendos e desdobramentos) via Yahoo Finance (`yfinance`), trata dias sem negociação e converte preços em retornos logarítmicos diários.
* **Métricas Históricas e Risco de Cauda (`risk_metrics.py`):**
  * Retorno Anualizado, Volatilidade Anualizada e **Índice de Sharpe** (base 252 dias úteis).
  * **Maximum Drawdown (MDD)** e série temporal de rebaixamento em relação ao topo histórico.
  * Comparação direta entre **VaR Histórico**, **VaR Paramétrico (Normal)** e **CVaR / Expected Shortfall Histórico** (90%, 95% e 99% de confiança).
  * **Matriz de Correlação** para avaliação prática de diversificação entre ativos.
* **Simulação Estocástica de Monte Carlo (`monte_carlo.py`):**
  * Projeção de até **10.000 trajetórias futuras** da carteira utilizando **Movimento Browniano Geométrico (GBM)**.
  * Preservação da estrutura de dependência entre os ativos por meio da **Decomposição de Cholesky** da matriz de covariância.
  * Estimativa de probabilidade de prejuízo, distribuição final de capital, **VaR** e **CVaR** no horizonte projetado.
* **Dashboard Interativo (`app.py`):** Interface web construída com **Streamlit** e gráficos dinâmicos em **Plotly**, permitindo ajustar tickers, pesos, período, nível de confiança e parâmetros de simulação em tempo real.

---

## Fundamentação Matemática

1. **Retornos Logarítmicos:**
   $$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$
   Utilizados pela propriedade de aditividade temporal e compatibilidade com processos estocásticos contínuos.

2. **Value at Risk (VaR) e Expected Shortfall (CVaR):**
   * **VaR ($\alpha$):** Percentil inferior correspondente a $(1 - \alpha)$ da distribuição de retornos.
   * **CVaR ($\alpha$):** Valor esperado das perdas condicionadas à ultrapassagem do VaR:
     $$\text{CVaR}_\alpha = \mathbb{E}[R \mid R \le \text{VaR}_\alpha]$$
     Métrica coerente de risco amplamente adotada em frameworks regulatórios (como Basileia e Solvência II) por capturar a severidade média nos cenários extremos.

3. **Movimento Browniano Geométrico Multivariado (Cholesky):**
   A matriz de covariância histórica $\Sigma$ é decomposta em $\Sigma = L L^T$. choques normais padrão independentes $Z \sim \mathcal{N}(0, I)$ são correlacionados via $\varepsilon = Z L^T$, evoluindo os preços discretamente por:
   $$S_t = S_{t-1} \cdot \exp\left(\left(\mu - \frac{1}{2}\sigma^2\right)\Delta t + \varepsilon_t \sqrt{\Delta t}\right)$$

---

## Estrutura do Repositório

```text
monitor-risco-carteira/
├── data_loader.py      # Coleta e limpeza de dados de mercado (Yahoo Finance)
├── risk_metrics.py     # Cálculo de VaR, CVaR, Sharpe, Drawdown e Correlação
├── monte_carlo.py      # Simulação de Monte Carlo correlacionada (Cholesky)
├── app.py              # Interface interativa com Streamlit e Plotly
├── requirements.txt    # Dependências do projeto
└── README.md           # Documentação do projeto
```

---

## Como Executar Localmente

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/seu-usuario/monitor-risco-carteira.git
   cd monitor-risco-carteira
   ```

2. **Crie e ative um ambiente virtual:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Inicie a aplicação:**
   ```bash
   streamlit run app.py
   ```

---

## Próximos Passos (Roadmap)

* Inclusão de taxa livre de risco dinâmica (série histórica da Selic / CDI via API do Banco Central).
* Otimização de carteira pela Fronteira Eficiente de Markowitz (mínima variância e máximo Sharpe).
* Testes de estresse histórico (simulação de cenários de crise específicos).