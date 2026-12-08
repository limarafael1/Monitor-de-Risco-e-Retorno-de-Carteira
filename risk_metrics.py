import numpy as np
import pandas as pd
from scipy.stats import norm

DIAS_UTEIS_ANO = 252


def normalizar_pesos(pesos: list[float] | np.ndarray, n_ativos: int) -> np.ndarray:
    """Valida e normaliza os pesos da carteira para somarem 1.0."""
    w = np.asarray(pesos, dtype=float)
    if len(w) != n_ativos:
        raise ValueError(f"Quantidade de pesos ({len(w)}) diferente do número de ativos ({n_ativos}).")
    if np.any(w < 0):
        raise ValueError("Pesos negativos não são suportados nesta versão do modelo.")
    soma = np.sum(w)
    if soma <= 0:
        raise ValueError("A soma dos pesos deve ser maior que zero.")
    return w / soma


def calcular_retorno_carteira(retornos_ativos: pd.DataFrame, pesos: list[float] | np.ndarray) -> pd.Series:
    """Calcula a série diária de retornos logarítmicos da carteira."""
    w = normalizar_pesos(pesos, retornos_ativos.shape[1])
    retorno_carteira = retornos_ativos.dot(w)
    retorno_carteira.name = "Carteira"
    return retorno_carteira


def calcular_maximum_drawdown(retorno_log_carteira: pd.Series) -> tuple[float, pd.Series]:
    """
    Calcula o Maximum Drawdown (em percentual decimal, ex.: -0.18 para -18%)
    e retorna também a série histórica de drawdown.
    """
    # Converte retornos logarítmicos em índice de riqueza acumulado (base 1.0)
    curva_capital = np.exp(retorno_log_carteira.cumsum())
    pico_acumulado = curva_capital.cummax()
    drawdown_serie = (curva_capital - pico_acumulado) / pico_acumulado
    max_drawdown = float(drawdown_serie.min())
    return max_drawdown, drawdown_serie


def resumir_metricas_risco(
    retornos_ativos: pd.DataFrame,
    pesos: list[float] | np.ndarray,
    confianca: float = 0.95,
    taxa_livre_risco_anual: float = 0.0,
) -> dict:
    """
    Calcula métricas-chave de retorno, volatilidade, drawdown, VaR e CVaR da carteira.
    """
    if not (0.50 < confianca < 0.999):
        raise ValueError("O nível de confiança deve estar entre 0.50 e 0.999 (ex.: 0.95 ou 0.99).")

    w = normalizar_pesos(pesos, retornos_ativos.shape[1])
    r_p = calcular_retorno_carteira(retornos_ativos, w)

    media_diaria = float(r_p.mean())
    vol_diaria = float(r_p.std(ddof=1))

    retorno_anual = media_diaria * DIAS_UTEIS_ANO
    vol_anual = vol_diaria * np.sqrt(DIAS_UTEIS_ANO)

    sharpe_anual = (
        (retorno_anual - taxa_livre_risco_anual) / vol_anual
        if vol_anual > 0
        else np.nan
    )

    mdd, serie_dd = calcular_maximum_drawdown(r_p)

    # Cauda inferior corresponde a (1 - confianca)
    alpha = 1.0 - confianca

    # VaR e CVaR Históricos (retornos logarítmicos negativos indicam perda)
    var_hist_log = float(np.percentile(r_p, alpha * 100))
    piores_retornos = r_p[r_p <= var_hist_log]
    cvar_hist_log = float(piores_retornos.mean()) if len(piores_retornos) > 0 else var_hist_log

    # VaR Paramétrico (distribuição normal)
    z_score = float(norm.ppf(alpha))
    var_param_log = media_diaria + z_score * vol_diaria

    # Conversão aproximada de retorno logarítmico para variação percentual simples: exp(r) - 1
    var_hist_pct = float(np.expm1(var_hist_log))
    cvar_hist_pct = float(np.expm1(cvar_hist_log))
    var_param_pct = float(np.expm1(var_param_log))

    return {
        "confianca": confianca,
        "retorno_anual_log": retorno_anual,
        "vol_anual_log": vol_anual,
        "sharpe_anual": sharpe_anual,
        "max_drawdown": mdd,
        "var_historico_pct": var_hist_pct,
        "cvar_historico_pct": cvar_hist_pct,
        "var_parametrico_pct": var_param_pct,
        "matriz_correlacao": retornos_ativos.corr(),
        "serie_drawdown": serie_dd,
        "retorno_diario_carteira": r_p,
    }


if __name__ == "__main__":
    from data_loader import buscar_dados_ativos, calcular_retornos_log

    ativos = ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "IVVB11.SA"]
    pesos_teste = [0.25, 0.25, 0.25, 0.25]

    precos = buscar_dados_ativos(ativos, "2023-01-01", "2026-12-01")
    retornos = calcular_retornos_log(precos)
    metricas = resumir_metricas_risco(retornos, pesos_teste, confianca=0.95)

    print(f"Retorno anualizado (log): {metricas['retorno_anual_log']:.2%}")
    print(f"Volatilidade anualizada:  {metricas['vol_anual_log']:.2%}")
    print(f"Sharpe anual (rf=0%):     {metricas['sharpe_anual']:.2f}")
    print(f"Maximum Drawdown:         {metricas['max_drawdown']:.2%}")
    print(f"VaR Histórico (95%):      {metricas['var_historico_pct']:.2%}")
    print(f"CVaR Histórico (95%):     {metricas['cvar_historico_pct']:.2%}")
    print(f"VaR Paramétrico (95%):    {metricas['var_parametrico_pct']:.2%}")
    print("\nMatriz de Correlação:")
    print(metricas["matriz_correlacao"].round(2))