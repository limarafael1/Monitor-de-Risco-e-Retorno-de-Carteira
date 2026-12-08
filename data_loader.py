import tempfile
import yfinance as yf
import pandas as pd
import numpy as np


def _configurar_cache_yfinance() -> None:
    """Direciona o cache do yfinance para uma pasta temporária local para evitar 'database is locked'."""
    try:
        cache_dir = tempfile.gettempdir()
        yf.set_tz_cache_location(cache_dir)
    except Exception:
        pass


def buscar_dados_ativos(tickers: list[str], data_inicio: str, data_fim: str) -> pd.DataFrame:
    """
    Baixa preços ajustados de fechamento do Yahoo Finance e limpa valores ausentes.
    """
    _configurar_cache_yfinance()
    tickers_limpos = [t.strip().upper() for t in tickers if t.strip()]

    bruto = yf.download(
        tickers_limpos,
        start=data_inicio,
        end=data_fim,
        auto_adjust=True,
        threads=False,
        progress=False,
    )

    if bruto.empty:
        raise ValueError("Nenhum dado retornado pelo Yahoo Finance para o período e tickers informados.")

    # Extrai a coluna Close tratando MultiIndex (padrão em versões recentes do yfinance)
    if isinstance(bruto.columns, pd.MultiIndex):
        if "Close" in bruto.columns.get_level_values(0):
            dados = bruto["Close"].copy()
        else:
            dados = bruto.xs("Close", axis=1, level=-1).copy()
    else:
        dados = bruto[["Close"]].copy() if "Close" in bruto.columns else bruto.copy()

    if isinstance(dados, pd.Series):
        dados = dados.to_frame(name=tickers_limpos[0])

    # Remove colunas totalmente vazias e avisa quais ativos falharam
    colunas_vazias = [col for col in dados.columns if dados[col].dropna().empty]
    if colunas_vazias:
        print(f"Aviso: sem dados válidos para {colunas_vazias}. Removendo do cálculo.")
        dados = dados.drop(columns=colunas_vazias)

    dados = dados.dropna(how="all").ffill().dropna()
    return dados


def calcular_retornos_log(precos: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula os retornos logarítmicos diários: ln(P_t / P_{t-1}).
    """
    if precos.empty or len(precos) < 2:
        raise ValueError("Série de preços insuficiente para calcular retornos logarítmicos.")

    retornos = np.log(precos / precos.shift(1)).dropna()
    return retornos


if __name__ == "__main__":
    ativos_teste = ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "IVVB11.SA"]
    precos = buscar_dados_ativos(ativos_teste, "2023-01-01", "2026-12-01")
    retornos = calcular_retornos_log(precos)

    print("Últimas linhas de preços ajustados:")
    print(precos.tail(3))
    print("\nResumo estatístico dos retornos diários:")
    print(retornos.describe())