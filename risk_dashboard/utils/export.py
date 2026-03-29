"""
utils/export.py
===============
Generates downloadable reports in CSV and PDF formats.

CSV  : Raw time-series data + summary statistics in a single file.
PDF  : Clean text summary suitable for a portfolio report (uses reportlab).
"""

import io
import numpy as np
import pandas as pd
from datetime import datetime


# ── CSV export ─────────────────────────────────────────────────────────────────

def export_csv_report(
    port_values:    pd.Series,
    port_returns:   pd.Series,
    drawdown_ser:   pd.Series,
    roll_vol:       pd.Series,
    asset_returns:  pd.DataFrame,
    var_results:    dict,
    conf_levels:    list[float],
    ann_vol:        float,
    ann_return:     float,
    sharpe:         float,
    max_dd:         float,
    total_ret:      float,
) -> bytes:
    """
    Bundle all time-series and summary stats into a UTF-8 CSV.

    Returns
    -------
    Bytes object suitable for st.download_button.
    """
    buf = io.StringIO()

    # ── Section 1: Summary statistics ──
    buf.write("PORTFOLIO RISK REPORT\n")
    buf.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    buf.write("SUMMARY STATISTICS\n")
    buf.write(f"Total Return,{total_ret:.4%}\n")
    buf.write(f"Annualised Return,{ann_return:.4%}\n")
    buf.write(f"Annualised Volatility,{ann_vol:.4%}\n")
    buf.write(f"Sharpe Ratio,{sharpe:.4f}\n")
    buf.write(f"Maximum Drawdown,{max_dd:.4%}\n")

    for cl in sorted(conf_levels):
        buf.write(f"Historical VaR {int(cl*100)}%,{var_results[cl]['historical']:.4%}\n")
        buf.write(f"Parametric VaR {int(cl*100)}%,{var_results[cl]['parametric']:.4%}\n")

    buf.write("\n")

    # ── Section 2: Time-series ──
    ts_df = pd.DataFrame({
        "Portfolio_Value":       port_values,
        "Daily_Return":          port_returns,
        "Drawdown":              drawdown_ser,
        "Rolling_Volatility_Ann": roll_vol,
    }).dropna()

    for col in asset_returns.columns:
        ts_df[f"Return_{col}"] = asset_returns[col]

    buf.write("TIME SERIES\n")
    ts_df.to_csv(buf)

    return buf.getvalue().encode("utf-8")


# ── PDF export ─────────────────────────────────────────────────────────────────

def export_pdf_report(
    assets:       list[str],
    weights:      np.ndarray,
    var_results:  dict,
    conf_levels:  list[float],
    ann_vol:      float,
    ann_return:   float,
    sharpe:       float,
    max_dd:       float,
    total_ret:    float,
    start_date:   str,
    end_date:     str,
    initial_capital: float,
) -> bytes:
    """
    Generate a clean PDF summary report using reportlab.

    Falls back to a plain-text PDF-like byte string if reportlab is unavailable.

    Returns
    -------
    Bytes of the PDF document.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        )

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            leftMargin=0.85 * inch,
            rightMargin=0.85 * inch,
            topMargin=0.85 * inch,
            bottomMargin=0.85 * inch,
        )

        styles  = getSampleStyleSheet()
        palette = {
            "navy":  colors.HexColor("#0d1117"),
            "blue":  colors.HexColor("#1f6feb"),
            "grey":  colors.HexColor("#8b949e"),
            "green": colors.HexColor("#3fb950"),
            "red":   colors.HexColor("#f85149"),
        }

        title_style = ParagraphStyle(
            "Title",
            parent=styles["Normal"],
            fontSize=16,
            fontName="Helvetica-Bold",
            textColor=palette["navy"],
            spaceAfter=4,
        )
        sub_style = ParagraphStyle(
            "Sub",
            parent=styles["Normal"],
            fontSize=9,
            fontName="Helvetica",
            textColor=palette["grey"],
            spaceAfter=16,
        )
        section_style = ParagraphStyle(
            "Section",
            parent=styles["Normal"],
            fontSize=10,
            fontName="Helvetica-Bold",
            textColor=palette["blue"],
            spaceBefore=14,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "Body",
            parent=styles["Normal"],
            fontSize=9,
            fontName="Helvetica",
            textColor=palette["navy"],
            leading=14,
        )

        # ── Table style helper ──
        def make_table_style(header_bg=palette["navy"]):
            return TableStyle([
                ("BACKGROUND",   (0, 0), (-1,  0), header_bg),
                ("TEXTCOLOR",    (0, 0), (-1,  0), colors.white),
                ("FONTNAME",     (0, 0), (-1,  0), "Helvetica-Bold"),
                ("FONTSIZE",     (0, 0), (-1, -1), 8.5),
                ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#30363d")),
                ("ROWBACKGROUNDS",(0, 1), (-1, -1),
                 [colors.HexColor("#f6f8fa"), colors.white]),
                ("LEFTPADDING",  (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING",   (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
            ])

        story = []

        # ── Header ──
        story.append(Paragraph("Portfolio Risk Analytics Report", title_style))
        story.append(Paragraph(
            f"Period: {start_date} → {end_date}  |  "
            f"Initial Capital: ${initial_capital:,.0f}  |  "
            f"Generated: {datetime.now().strftime('%Y-%m-%d')}",
            sub_style
        ))
        story.append(HRFlowable(width="100%", thickness=1,
                                color=palette["blue"], spaceAfter=10))

        # ── Portfolio composition ──
        story.append(Paragraph("PORTFOLIO COMPOSITION", section_style))
        comp_data = [["Ticker", "Weight"]]
        for a, w in zip(assets, weights):
            comp_data.append([a, f"{w:.2%}"])
        comp_tbl = Table(comp_data, colWidths=[2.5 * inch, 1.5 * inch])
        comp_tbl.setStyle(make_table_style())
        story.append(comp_tbl)
        story.append(Spacer(1, 10))

        # ── Performance summary ──
        story.append(Paragraph("PERFORMANCE SUMMARY", section_style))
        perf_data = [
            ["Metric", "Value"],
            ["Total Return",           f"{total_ret:+.2%}"],
            ["Annualised Return",      f"{ann_return:+.2%}"],
            ["Annualised Volatility",  f"{ann_vol:.2%}"],
            ["Sharpe Ratio",           f"{sharpe:.3f}"],
            ["Maximum Drawdown",       f"{max_dd:.2%}"],
        ]
        perf_tbl = Table(perf_data, colWidths=[3 * inch, 2 * inch])
        perf_tbl.setStyle(make_table_style())
        story.append(perf_tbl)
        story.append(Spacer(1, 10))

        # ── VaR summary ──
        story.append(Paragraph("VALUE AT RISK (1-DAY HORIZON)", section_style))
        var_data = [["Confidence Level", "Historical VaR", "Parametric VaR"]]
        for cl in sorted(conf_levels):
            var_data.append([
                f"{int(cl * 100)}%",
                f"{var_results[cl]['historical']:.3%}",
                f"{var_results[cl]['parametric']:.3%}",
            ])
        var_tbl = Table(var_data, colWidths=[2 * inch, 2 * inch, 2 * inch])
        var_tbl.setStyle(make_table_style())
        story.append(var_tbl)
        story.append(Spacer(1, 10))

        # ── Methodology note ──
        story.append(Paragraph("METHODOLOGY", section_style))
        story.append(Paragraph(
            "<b>Historical VaR:</b> Non-parametric approach. Daily P&L history is sorted "
            "and the loss at the (1−confidence) percentile is reported. No distributional "
            "assumptions are made.<br/><br/>"
            "<b>Parametric VaR:</b> Variance-covariance method. Assumes normally distributed "
            "daily returns. VaR = μ + z·σ where z is the standard normal quantile at the "
            "chosen confidence level.<br/><br/>"
            "<b>Monte Carlo:</b> Forward paths are constructed by bootstrapping (sampling "
            "with replacement) from the historical daily return series. This preserves "
            "empirical fat-tails and avoids normality assumptions.<br/><br/>"
            "<b>Disclaimer:</b> This report is for illustrative purposes only and does not "
            "constitute investment advice.",
            body_style,
        ))

        doc.build(story)
        return buf.getvalue()

    except ImportError:
        # Fallback: return a minimal plain-text file disguised as PDF bytes
        text = (
            f"PORTFOLIO RISK REPORT\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d')}\n\n"
            f"Install 'reportlab' for a formatted PDF.\n\n"
            f"Total Return       : {total_ret:+.2%}\n"
            f"Annualised Return  : {ann_return:+.2%}\n"
            f"Annualised Volatility: {ann_vol:.2%}\n"
            f"Sharpe Ratio       : {sharpe:.3f}\n"
            f"Maximum Drawdown   : {max_dd:.2%}\n"
        )
        return text.encode("utf-8")
