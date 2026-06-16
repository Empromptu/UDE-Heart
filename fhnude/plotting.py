import numpy as np
import plotly.graph_objects as go

COLORS = {
    "N": "#228833",
    "V": "#EE6677",
    "A": "#CCBB44",
    "L": "#4477AA",
    "R": "#AA3377",
    "other": "#BBBBBB",
}

_THEME = dict(
    font=dict(family="Arial, sans-serif", size=13, color="#2c3e50"),
    plot_bgcolor="#ffffff",
    paper_bgcolor="#ffffff",
    xaxis=dict(showgrid=True, gridcolor="#e8e8e8", gridwidth=0.5,
               zerolinecolor="#cccccc", zerolinewidth=1, title_standoff=8),
    yaxis=dict(showgrid=True, gridcolor="#e8e8e8", gridwidth=0.5,
               zerolinecolor="#cccccc", zerolinewidth=1, title_standoff=8),
    margin=dict(l=60, r=30, t=50, b=60),
    legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center",
                bgcolor="rgba(255,255,255,0.85)", bordercolor="#ddd", borderwidth=1),
    hovermode="x unified",
)


def _make_layout(**overrides):
    layout = dict(**_THEME)
    layout.update(overrides)
    return go.Layout(**layout)


def plot_ecg(signal, t, title="ECG", ylabel="Voltaje (mV)"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=signal, mode="lines",
        line=dict(color="#1a1a2e", width=1.2), name="ECG",
        hovertemplate="t=%{x:.2f}s<br>%{y:.3f}mV",
    ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Tiempo (s)", yaxis_title=ylabel,
    ))
    return fig


def plot_annotated_ecg(signal, t, samples, categories, title="ECG con Anotaciones"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=signal, mode="lines",
        line=dict(color="#1a1a2e", width=1.2), name="Lead II",
        hovertemplate="t=%{x:.2f}s<br>%{y:.3f}mV",
    ))
    for cat in ["N", "V", "A", "other"]:
        mask = [i for i, c in enumerate(categories) if c == cat]
        if not mask:
            continue
        peaks = samples[mask]
        valid = [p for p in peaks if 0 <= p < len(signal)]
        if valid:
            fig.add_trace(go.Scatter(
                x=[t[p] for p in valid],
                y=[signal[p] for p in valid],
                mode="markers",
                marker=dict(symbol="circle", size=8,
                            color=COLORS.get(cat, "#BBBBBB"),
                            line=dict(color="white", width=1)),
                name=cat,
                hovertemplate=f"R: %{{x:.2f}}s<br>%{{y:.3f}}mV<br>Tipo: {cat}",
            ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Tiempo (s)", yaxis_title="Voltaje (mV)",
    ))
    return fig


def plot_beat_distribution(categories, title="Distribucion de Latidos"):
    from collections import Counter
    counts = Counter(categories)
    cats = sorted(counts.keys())
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cats, y=[counts[c] for c in cats],
        marker=dict(color=[COLORS.get(c, "#BBBBBB") for c in cats],
                    line=dict(color="white", width=1.5)),
        text=[counts[c] for c in cats], textposition="outside",
        textfont=dict(size=14, color="#333"),
        hovertemplate="%{x}: %{y} beats",
    ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Tipo", yaxis_title="Cantidad", bargap=0.35,
    ))
    return fig


def plot_before_after(raw, filtered, t, title="Antes y Despues del Filtrado"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=raw, mode="lines",
        line=dict(color="#BBBBBB", width=1), name="Cruda", opacity=0.5,
    ))
    fig.add_trace(go.Scatter(
        x=t, y=filtered, mode="lines",
        line=dict(color="#4477AA", width=1.5), name="Filtrada",
    ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Tiempo (s)", yaxis_title="Voltaje (mV)",
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"),
    ))
    return fig


def plot_reconstruction(t, target, v_pred, w_pred, nn_out, error,
                        title="Reconstruccion UDE"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=target, mode="lines",
                             line=dict(color="#1a1a2e", width=2), name="ECG real"))
    fig.add_trace(go.Scatter(x=t, y=v_pred, mode="lines",
                             line=dict(color="#4477AA", width=2.5), name="UDE"))
    fig.add_trace(go.Scatter(x=t, y=w_pred, mode="lines",
                             line=dict(color="#AA3377", width=1.5, dash="dot"), name="w(t)"))
    fig.add_trace(go.Scatter(x=t, y=nn_out, mode="lines",
                             line=dict(color="#EE6677", width=1.5, dash="dash"), name="NN output"))
    fig.add_trace(go.Scatter(x=t, y=error, mode="lines",
                             line=dict(color="#e74c3c", width=1), name="Error", yaxis="y2"))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Tiempo (s)",
        yaxis_title="v (adimensional)",
        yaxis2=dict(title="Error", overlaying="y", side="right",
                    range=[-0.05, 0.05], showgrid=False),
    ))
    return fig


def plot_loss_curve(history, title="Curva de Perdida", adam_cutoff=200):
    iters = list(range(1, len(history) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=iters, y=history, mode="lines",
                             line=dict(color="#4477AA", width=2), name="MSE"))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Iteracion", type="log"),
        yaxis=dict(title="MSE", type="log"),
        shapes=[dict(type="line", x0=adam_cutoff, x1=adam_cutoff,
                     y0=min(history), y1=max(history),
                     line=dict(color="#EE6677", width=2, dash="dash"))],
        annotations=[dict(x=adam_cutoff + 10, y=max(history) / 2,
                          text="Adam -> L-BFGS", showarrow=False,
                          font=dict(size=11, color="#EE6677"), textangle=-90)],
    ))
    return fig


def plot_error_distribution(errors, threshold, title="Distribucion de Errores"):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=errors, nbinsx=40,
        marker=dict(color="#4477AA", line=dict(color="white", width=0.5)),
        opacity=0.8, name="Errores", histnorm="probability density",
    ))
    max_y = max(5, len(errors) ** 0.4)
    fig.add_trace(go.Scatter(
        x=[threshold, threshold], y=[0, max_y], mode="lines",
        line=dict(color="#EE6677", width=3, dash="dash"), name="Umbral mu+3sigma",
    ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(title="MSE de reconstruccion", type="log"),
        yaxis=dict(title="Densidad"),
    ))
    return fig


def plot_violin(errors_N, errors_V, errors_A, threshold,
                title="Error por Tipo de Latido"):
    fig = go.Figure()
    for data, name, color in [
        (errors_N, "Normal (N)", COLORS["N"]),
        (errors_V, "Ventricular (V)", COLORS["V"]),
        (errors_A, "Auricular (A)", COLORS["A"]),
    ]:
        fig.add_trace(go.Violin(
            y=data, name=name,
            box_visible=True, meanline_visible=True,
            marker_color=color, opacity=0.8, bandwidth=0.002,
        ))
    max_err = max(np.max(errors_V), np.max(errors_A)) * 1.2
    fig.add_trace(go.Scatter(
        x=[-0.5, 3.5], y=[threshold, threshold], mode="lines",
        line=dict(color="#AA3377", width=2.5, dash="dash"), name="Umbral",
    ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Tipo de Latido"),
        yaxis=dict(title="MSE (log)", type="log"),
        shapes=[dict(type="rect", x0=-0.5, x1=2.5, y0=threshold, y1=max_err,
                     fillcolor="#EE6677", opacity=0.05, layer="below",
                     line=dict(width=0))],
    ))
    return fig


def plot_prematurity(pi_N, pi_V, pi_A, threshold,
                     title="Indice de Prematuridad (RR) por Tipo de Latido"):
    fig = go.Figure()
    for data, name, color in [
        (pi_N, "Normal (N)", COLORS["N"]),
        (pi_V, "Ventricular (V)", COLORS["V"]),
        (pi_A, "Auricular (A)", COLORS["A"]),
    ]:
        data = np.asarray(data)
        data = data[~np.isnan(data)]
        fig.add_trace(go.Violin(
            y=data, name=name,
            box_visible=True, meanline_visible=True,
            marker_color=color, opacity=0.8,
        ))
    fig.add_trace(go.Scatter(
        x=[-0.5, 3.5], y=[threshold, threshold], mode="lines",
        line=dict(color="#AA3377", width=2.5, dash="dash"),
        name=f"Umbral ({threshold:.2f})",
    ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Tipo de Latido"),
        yaxis=dict(title="RR previo / mediana local"),
        shapes=[dict(type="rect", x0=-0.5, x1=2.5, y0=0, y1=threshold,
                     fillcolor="#EE6677", opacity=0.05, layer="below",
                     line=dict(width=0))],
    ))
    return fig


def plot_confusion_matrix(TN, FP, FN, TP, title="Matriz de Confusion"):
    z = [[TN, FP], [FN, TP]]
    text = [
        [f"{TN} ({100 * TN // max(TN + FN, 1)}%)", f"{FP} ({100 * FP // max(FP + TP, 1)}%)"],
        [f"{FN} ({100 * FN // max(TN + FN, 1)}%)", f"{TP} ({100 * TP // max(FP + TP, 1)}%)"],
    ]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=z, x=["Normal", "Arritmia"], y=["Normal", "Arritmia"],
        text=text, texttemplate="%{text}",
        textfont=dict(size=14, color="white"),
        colorscale=[[0, "#f0f0f0"], [1, "#4477AA"]],
        showscale=False,
        hovertemplate="Real: %{y}<br>Predicho: %{x}<br>Conteo: %{z}",
    ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Predicho", yaxis_title="Real",
        yaxis=dict(autorange="reversed"),
        width=500, height=500,
    ))
    return fig


def plot_roc(FPR, TPR, AUC, threshold_idx=None, title="Curva ROC"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color="#BBBBBB", width=1.5, dash="dash"), name="Aleatorio",
    ))
    fig.add_trace(go.Scatter(
        x=FPR, y=TPR, mode="lines",
        line=dict(color="#4477AA", width=2.5),
        fill="tozeroy", fillcolor="rgba(68,119,170,0.15)",
        name=f"ROC (AUC = {AUC:.4f})",
    ))
    if threshold_idx is not None and threshold_idx > 0:
        fig.add_trace(go.Scatter(
            x=[FPR[threshold_idx]], y=[TPR[threshold_idx]],
            mode="markers+text",
            marker=dict(symbol="star", size=14, color="#EE6677",
                        line=dict(color="white", width=2)),
            text=["Umbral"], textposition="top center",
            textfont=dict(size=11, color="#EE6677"), name="Umbral actual",
        ))
    fig.update_layout(_make_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="FPR (1 - Especificidad)", range=[0, 1]),
        yaxis=dict(title="TPR (Sensibilidad)", range=[0, 1]),
        width=600, height=550,
        annotations=[dict(x=0.7, y=0.3, text=f"AUC = {AUC:.4f}",
                          showarrow=False, font=dict(size=18, color="#4477AA"))],
    ))
    return fig


def plot_detection_timeseries(ecg, t, r_peaks, detected, normal,
                              threshold=None, errors=None,
                              title="Deteccion en Tiempo Real"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=ecg, mode="lines",
        line=dict(color="#333333", width=1.2), name="Lead II",
        hovertemplate="t=%{x:.2f}s<br>%{y:.3f}mV",
    ))
    fig.add_trace(go.Scatter(
        x=[t[i] for i in normal], y=[ecg[i] for i in normal],
        mode="markers",
        marker=dict(symbol="circle", size=8, color=COLORS["N"],
                    line=dict(color="white", width=1)),
        name="Normal",
    ))
    fig.add_trace(go.Scatter(
        x=[t[i] for i in detected], y=[ecg[i] for i in detected],
        mode="markers",
        marker=dict(symbol="x-thin", size=10, color=COLORS["V"],
                    line=dict(color="white", width=1)),
        name="Arritmia detectada",
    ))
    layout_kwargs = dict(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Tiempo (s)",
        yaxis_title="Voltaje (mV)",
    )
    if errors is not None and len(errors) > 0:
        err_scaled = np.array(errors) / np.max(np.abs(errors)) * np.max(np.abs(ecg))
        fig.add_trace(go.Scatter(
            x=t[:len(errors)], y=err_scaled,
            mode="lines+markers",
            line=dict(color="#e74c3c", width=1, dash="dot"),
            marker=dict(size=6),
            name="Error (escalado)", yaxis="y2",
        ))
        layout_kwargs["yaxis2"] = dict(title="Error", overlaying="y", side="right",
                                       range=[-1.2, 1.2], showgrid=False)
    fig.update_layout(_make_layout(**layout_kwargs))
    return fig
