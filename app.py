import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import buscar_dados_ativos, calcular_retornos_log
from monte_carlo import simular_monte_carlo_carteira
from risk_metrics import normalizar_pesos, resumir_metricas_risco

st.set_page_config(
    page_title="Monitor de Risco e Retorno de Carteira",
    layout="wide",
)

st.title("Monitor de Risco e Retorno de Carteira")
st.caption("Análise quantitativa de risco histórico, correlação e simulação de Monte Carlo (Cholesky)")

# --- Barra Lateral: Parâmetros ---
with st.sidebar:
    st.header("Configuração da Carteira")
    tickers_texto = st.text_input(
        "Tickers (separados por vírgula)",
        value="PETR4.SA, VALE3.SA, ITUB4.SA, IVVB11.SA",
    )
    tickers = [t.strip().upper() for t in tickers_texto.split(",") if t.strip()]

    col_d1, col_d2 = st.columns(2)
    data_inicio = col_d1.date_input("Data inicial", value=pd.to_datetime("2023-01-01"))
    data_fim = col_d2.date_input("Data final", value=pd.to_datetime("2026-12-01"))

    confianca = st.select_slider(
        "Nível de confiança (VaR / CVaR)",
        options=[0.90, 0.95, 0.99],
        value=0.95,
    )

    st.subheader("Pesos da Carteira")
    pesos_raw = []
    peso_padrao = round(100.0 / max(len(tickers), 1), 1)
    for ticker in tickers:
        p = st.number_input(
            f"Peso {ticker} (%)",
            min_value=0.0,
            max_value=100.0,
            value=peso_padrao,
            step=5.0,
            key=f"peso_{ticker}",
        )
        pesos_raw.append(p)

    st.subheader("Simulação de Monte Carlo")
    capital_inicial = st.number_input(
        "Capital inicial (R$)",
        min_value=1000.0,
        value=100000.0,
        step=5000.0,
    )
    horizonte_dias = st.slider("Horizonte (dias úteis)", min_value=21, max_value=504, value=252, step=21)
    n_simulacoes = st.select_slider(
        "Número de simulações",
        options=[1000, 2500, 5000, 10000],
        value=5000,
    )


@st.cache_data(show_spinner="Buscando cotações no Yahoo Finance...")
def carregar_dados_cached(lista_tickers: tuple[str, ...], inicio: str, fim: str) -> pd.DataFrame:
    return buscar_dados_ativos(list(lista_tickers), inicio, fim)


if len(tickers) < 1:
    st.warning("Informe pelo menos um ticker válido na barra lateral.")
    st.stop()

if data_inicio >= data_fim:
    st.error("A data inicial deve ser anterior à data final.")
    st.stop()

try:
    precos = carregar_dados_cached(tuple(tickers), str(data_inicio), str(data_fim))
    retornos = calcular_retornos_log(precos)
except Exception as exc:
    st.error(f"Erro ao obter ou processar os dados: {exc}")
    st.stop()

ativos_validos = list(retornos.columns)
pesos_ajustados_input = pesos_raw[: len(ativos_validos)]
if sum(pesos_ajustados_input) <= 0:
    pesos_ajustados_input = [1.0] * len(ativos_validos)

pesos_norm = normalizar_pesos(pesos_ajustados_input, len(ativos_validos))
if not np.isclose(sum(pesos_ajustados_input), 100.0):
    st.info(
        "Pesos normalizados automaticamente para somarem 100%: "
        + ", ".join(f"{a}: {w:.1%}" for a, w in zip(ativos_validos, pesos_norm))
    )

metricas = resumir_metricas_risco(retornos[ativos_validos], pesos_norm, confianca=confianca)
mc = simular_monte_carlo_carteira(
    retornos_ativos=retornos[ativos_validos],
    pesos=pesos_norm,
    horizonte_dias=horizonte_dias,
    n_simulacoes=n_simulacoes,
    capital_inicial=capital_inicial,
    confianca=confianca,
    seed=42,
)

# --- KPIs Principais ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Retorno Anual (Log)", f"{metricas['retorno_anual_log']:.2%}")
k2.metric("Volatilidade Anual", f"{metricas['vol_anual_log']:.2%}")
k3.metric("Sharpe Ratio", f"{metricas['sharpe_anual']:.2f}")
k4.metric("Max Drawdown", f"{metricas['max_drawdown']:.2%}")
k5.metric(f"CVaR Diário ({confianca:.0%})", f"{metricas['cvar_historico_pct']:.2%}")

st.divider()

# --- Abas Analíticas ---
aba1, aba2, aba3, aba4 = st.tabs(
    ["Evolução & Drawdown", "Monte Carlo", "Distribuição Diária", "Correlação"]
)

with aba1:
    curva_capital = np.exp(metricas["retorno_diario_carteira"].cumsum()) * capital_inicial
    fig_cap = go.Figure()
    fig_cap.add_trace(
        go.Scatter(x=curva_capital.index, y=curva_capital.values, mode="lines", name="Capital Histórico (R$)")
    )
    fig_cap.update_layout(
        title="Evolução Histórica do Capital (Baseado nos Pesos Atuais)",
        xaxis_title="Data",
        yaxis_title="Valor (R$)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_cap, use_container_width=True)

    serie_dd = metricas["serie_drawdown"] * 100
    fig_dd = go.Figure()
    fig_dd.add_trace(
        go.Scatter(
            x=serie_dd.index,
            y=serie_dd.values,
            fill="tozeroy",
            mode="lines",
            name="Drawdown (%)",
        )
    )
    fig_dd.update_layout(
        title="Drawdown Histórico (% abaixo do pico)",
        xaxis_title="Data",
        yaxis_title="Drawdown (%)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_dd, use_container_width=True)

with aba2:
    c_mc1, c_mc2, c_mc3, c_mc4 = st.columns(4)
    c_mc1.metric("Valor Mediano Final", f"R$ {mc['valor_mediano_final']:,.2f}")
    c_mc2.metric("Prob. de Prejuízo", f"{mc['prob_prejuizo']:.2%}")
    c_mc3.metric(f"VaR Horizonte ({confianca:.0%})", f"{mc['var_horizonte_pct']:.2%}")
    c_mc4.metric(f"CVaR Horizonte ({confianca:.0%})", f"{mc['cvar_horizonte_pct']:.2%}")

    traj = mc["trajetorias_valor"]
    p10 = np.percentile(traj, 10, axis=1)
    p50 = np.percentile(traj, 50, axis=1)
    p90 = np.percentile(traj, 90, axis=1)
    dias = np.arange(traj.shape[0])

    fig_mc = go.Figure()
    fig_mc.add_trace(go.Scatter(x=dias, y=p90, mode="lines", name="Percentil 90", line=dict(dash="dash")))
    fig_mc.add_trace(go.Scatter(x=dias, y=p50, mode="lines", name="Mediana (P50)"))
    fig_mc.add_trace(
        go.Scatter(
            x=dias,
            y=p10,
            mode="lines",
            name="Percentil 10",
            fill="tonexty",
            line=dict(dash="dot"),
        )
    )
    fig_mc.update_layout(
        title=f"Projeção de Monte Carlo ({n_simulacoes} caminhos | {horizonte_dias} dias úteis)",
        xaxis_title="Dias úteis à frente",
        yaxis_title="Valor da Carteira (R$)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_mc, use_container_width=True)

    ret_pct = mc["retornos_totais"] * 100
    fig_hist_mc = px.histogram(
        x=ret_pct,
        nbins=60,
        title=f"Distribuição de Retornos no Horizonte de {horizonte_dias} Dias (%)",
        labels={"x": "Retorno Total (%)", "y": "Frequência"},
    )
    fig_hist_mc.add_vline(
        x=mc["var_horizonte_pct"] * 100,
        line_dash="dash",
        annotation_text=f"VaR ({confianca:.0%}): {mc['var_horizonte_pct']:.2%}",
    )
    fig_hist_mc.add_vline(
        x=mc["cvar_horizonte_pct"] * 100,
        line_dash="dot",
        annotation_text=f"CVaR ({confianca:.0%}): {mc['cvar_horizonte_pct']:.2%}",
    )
    st.plotly_chart(fig_hist_mc, use_container_width=True)

with aba3:
    ret_diario_pct = np.expm1(metricas["retorno_diario_carteira"]) * 100
    fig_diario = px.histogram(
        x=ret_diario_pct,
        nbins=60,
        title="Distribuição dos Retornos Diários Históricos (%)",
        labels={"x": "Retorno Diário (%)", "y": "Frequência (dias)"},
    )
    fig_diario.update_yaxes(rangemode="tozero")

    var_h_x = metricas["var_historico_pct"] * 100
    var_p_x = metricas["var_parametrico_pct"] * 100
    cvar_h_x = metricas["cvar_historico_pct"] * 100

    fig_diario.add_vline(
        x=var_h_x,
        line_dash="dash",
        line_color="crimson",
        annotation_text=f"VaR Hist ({metricas['var_historico_pct']:.2%})",
        annotation_position="top left",
        annotation_yshift=10,
    )
    fig_diario.add_vline(
        x=var_p_x,
        line_dash="dot",
        line_color="navy",
        annotation_text=f"VaR Param ({metricas['var_parametrico_pct']:.2%})",
        annotation_position="top right",
        annotation_yshift=-12,
    )
    fig_diario.add_vline(
        x=cvar_h_x,
        line_dash="solid",
        line_color="darkred",
        annotation_text=f"CVaR Hist ({metricas['cvar_historico_pct']:.2%})",
        annotation_position="bottom left",
    )

    st.plotly_chart(fig_diario, use_container_width=True)

    st.caption(
        f"Comparação diária ({confianca:.0%}): VaR Histórico = {metricas['var_historico_pct']:.2%} | "
        f"CVaR Histórico = {metricas['cvar_historico_pct']:.2%} | "
        f"VaR Paramétrico (Normal) = {metricas['var_parametrico_pct']:.2%}."
    )

with aba4:
    corr = metricas["matriz_correlacao"]
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Matriz de Correlação dos Retornos Diários",
    )
    st.plotly_chart(fig_corr, use_container_width=True)