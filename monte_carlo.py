import numpy as np
import pandas as pd
from risk_metrics import normalizar_pesos


def simular_monte_carlo_carteira(
    retornos_ativos: pd.DataFrame,
    pesos: list[float] | np.ndarray,
    horizonte_dias: int = 252,
    n_simulacoes: int = 5000,
    capital_inicial: float = 100000.0,
    confianca: float = 0.95,
    seed: int | None = 42,
) -> dict:
    """
    Simula trajetórias futuras da carteira via Movimento Browniano Geométrico
    com ativos correlacionados via Decomposição de Cholesky.
    """
    if horizonte_dias < 1 or n_simulacoes < 100:
        raise ValueError("Use horizonte_dias >= 1 e n_simulacoes >= 100.")
    if capital_inicial <= 0:
        raise ValueError("O capital inicial deve ser maior que zero.")

    rng = np.random.default_rng(seed)

    w = normalizar_pesos(pesos, retornos_ativos.shape[1])
    n_ativos = retornos_ativos.shape[1]

    # Parâmetros diários estimados a partir dos log-retornos históricos
    mu_diario = retornos_ativos.mean().to_numpy(dtype=float)
    cov_diaria = retornos_ativos.cov().to_numpy(dtype=float)
    var_diaria = np.diag(cov_diaria)

    # Ajuste de drift para GBM em log-retornos: mu - 0.5 * sigma^2
    drift_diario = mu_diario - 0.5 * var_diaria

    # Decomposição de Cholesky (com pequeno jitter numérico caso a matriz seja quase singular)
    jitter = 1e-10
    for _ in range(5):
        try:
            cholesky_L = np.linalg.cholesky(cov_diaria + jitter * np.eye(n_ativos))
            break
        except np.linalg.LinAlgError:
            jitter *= 10
    else:
        raise ValueError("Matriz de covariância não é positiva definida para Cholesky.")

    # Array de trajetórias de valor da carteira: shape (horizonte_dias + 1, n_simulacoes)
    valor_carteira = np.empty((horizonte_dias + 1, n_simulacoes), dtype=float)
    valor_carteira[0, :] = capital_inicial

    # Valor inicial alocado em cada ativo
    valores_ativos = capital_inicial * w[None, :] * np.ones((n_simulacoes, n_ativos))

    for passo in range(1, horizonte_dias + 1):
        z = rng.standard_normal(size=(n_simulacoes, n_ativos))
        choques_correlacionados = z @ cholesky_L.T
        retornos_passo = np.exp(drift_diario[None, :] + choques_correlacionados)
        valores_ativos = valores_ativos * retornos_passo
        valor_carteira[passo, :] = valores_ativos.sum(axis=1)

    valores_finais = valor_carteira[-1, :]
    retornos_totais = (valores_finais - capital_inicial) / capital_inicial

    alpha = 1.0 - confianca
    var_horizonte_pct = float(np.percentile(retornos_totais, alpha * 100))
    piores_cenarios = retornos_totais[retornos_totais <= var_horizonte_pct]
    cvar_horizonte_pct = float(piores_cenarios.mean()) if len(piores_cenarios) > 0 else var_horizonte_pct

    prob_prejuizo = float(np.mean(retornos_totais < 0))

    return {
        "trajetorias_valor": valor_carteira,
        "valores_finais": valores_finais,
        "retornos_totais": retornos_totais,
        "valor_medio_final": float(np.mean(valores_finais)),
        "valor_mediano_final": float(np.median(valores_finais)),
        "prob_prejuizo": prob_prejuizo,
        "var_horizonte_pct": var_horizonte_pct,
        "cvar_horizonte_pct": cvar_horizonte_pct,
        "perda_maxima_var_reais": float(capital_inicial * var_horizonte_pct),
        "perda_media_cvar_reais": float(capital_inicial * cvar_horizonte_pct),
    }


if __name__ == "__main__":
    from data_loader import buscar_dados_ativos, calcular_retornos_log

    ativos = ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "IVVB11.SA"]
    pesos_teste = [0.25, 0.25, 0.25, 0.25]

    precos = buscar_dados_ativos(ativos, "2023-01-01", "2026-12-01")
    retornos = calcular_retornos_log(precos)

    mc = simular_monte_carlo_carteira(
        retornos_ativos=retornos,
        pesos=pesos_teste,
        horizonte_dias=252,
        n_simulacoes=5000,
        capital_inicial=100000.0,
        confianca=0.95,
        seed=42,
    )

    print(f"Capital inicial:        R$ 100.000,00")
    print(f"Valor médio em 252d:    R$ {mc['valor_medio_final']:,.2f}")
    print(f"Valor mediano em 252d:  R$ {mc['valor_mediano_final']:,.2f}")
    print(f"Probabilidade de perda: {mc['prob_prejuizo']:.2%}")
    print(f"VaR 1 ano (95%):        {mc['var_horizonte_pct']:.2%} (R$ {mc['perda_maxima_var_reais']:,.2f})")
    print(f"CVaR 1 ano (95%):       {mc['cvar_horizonte_pct']:.2%} (R$ {mc['perda_media_cvar_reais']:,.2f})")