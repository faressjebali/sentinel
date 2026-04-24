"""
SAP UserBehavior AnomalyDetector — Streamlit Dashboard
Launch: streamlit run app.py
"""

import ast
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

DATA_DIR   = Path(__file__).parent / 'data'
LOG_PATH   = DATA_DIR / 'erp_logs.csv'
SCORE_PATH = DATA_DIR / 'user_risk_scores.csv'

LABEL_COLOR = {
    'Low':      '#22c55e',
    'Medium':   '#f59e0b',
    'High':     '#f97316',
    'Critical': '#ef4444',
}
LABEL_ORDER = ['Low', 'Medium', 'High', 'Critical']

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title='SAP Anomaly Detector',
    page_icon='🔐',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown("""
<style>
    .metric-card {
        background: #1e293b; border-radius: 12px; padding: 1.2rem 1.5rem;
        border-left: 4px solid; margin-bottom: 0.5rem;
    }
    .risk-badge {
        display: inline-block; padding: 2px 10px; border-radius: 20px;
        font-size: 0.78rem; font-weight: 600;
    }
    div[data-testid="stDataFrameResizable"] { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data():
    if not SCORE_PATH.exists():
        return None, None
    risk = pd.read_csv(SCORE_PATH)
    risk['violated_rules'] = risk['violated_rules'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else []
    )
    risk['violated_descriptions'] = risk['violated_descriptions'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else []
    )
    logs = pd.read_csv(LOG_PATH, parse_dates=['timestamp']) if LOG_PATH.exists() else None
    return risk, logs


risk_df, logs_df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image('https://upload.wikimedia.org/wikipedia/commons/5/59/SAP_2011_logo.svg', width=80)
    st.title('SAP AnomalyDetector')
    st.caption('ERP User Behavior Intelligence')
    st.divider()

    if risk_df is not None:
        risk_filter = st.multiselect(
            'Filter by risk level',
            options=LABEL_ORDER,
            default=LABEL_ORDER,
        )
        role_filter = st.multiselect(
            'Filter by role',
            options=sorted(risk_df['role'].dropna().unique()),
            default=sorted(risk_df['role'].dropna().unique()),
        )
        st.divider()
        st.caption('Run `python pipeline.py` to refresh data.')
    else:
        st.warning('No data found.\nRun `python pipeline.py` first.')

# ── Guard ─────────────────────────────────────────────────────────────────────

if risk_df is None:
    st.error('Pipeline output not found. Run `python pipeline.py --force` to generate data.')
    st.stop()

filtered = risk_df[
    risk_df['risk_label'].isin(risk_filter) &
    risk_df['role'].isin(role_filter)
]

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_overview, tab_table, tab_drill, tab_sod = st.tabs([
    '📊 Overview', '📋 Risk Table', '🔍 User Drill-Down', '⚖️ SoD Violations'
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

with tab_overview:
    st.header('Risk Overview')

    total      = len(risk_df)
    critical   = (risk_df['risk_label'] == 'Critical').sum()
    high       = (risk_df['risk_label'] == 'High').sum()
    sod_users  = (risk_df['n_violations'] > 0).sum()
    anom_pct   = risk_df['is_anomalous'].mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Total Users',        total)
    c2.metric('Critical Risk',      critical,  delta=None)
    c3.metric('High Risk',          high)
    c4.metric('SoD Violations',     sod_users)
    c5.metric('Flagged (GT)',        f'{anom_pct:.0f}%')

    st.divider()
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.subheader('Risk Distribution')
        counts = risk_df['risk_label'].value_counts().reindex(LABEL_ORDER).fillna(0)
        fig_donut = go.Figure(go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.55,
            marker_colors=[LABEL_COLOR[l] for l in counts.index],
            textinfo='label+percent',
        ))
        fig_donut.update_layout(
            showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=300,
            paper_bgcolor='rgba(0,0,0,0)', font_color='white',
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_r:
        st.subheader('Score Components — All Users')
        comp_df = risk_df[['if_score', 'lstm_score', 'sod_score']].copy()
        comp_df.columns = ['Isolation Forest', 'LSTM Autoencoder', 'SoD Score']
        comp_melt = comp_df.melt(var_name='Model', value_name='Score')
        fig_box = px.box(
            comp_melt, x='Model', y='Score', color='Model',
            color_discrete_sequence=['#6366f1', '#06b6d4', '#f59e0b'],
            points='outliers',
        )
        fig_box.update_layout(
            showlegend=False, height=300,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white', yaxis_range=[0, 1],
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.subheader('Score Distribution by Risk Label')
    fig_strip = px.strip(
        risk_df, x='risk_label', y='risk_score',
        color='risk_label',
        color_discrete_map=LABEL_COLOR,
        category_orders={'risk_label': LABEL_ORDER},
        hover_data=['user_id', 'role', 'n_violations'],
    )
    fig_strip.update_layout(
        showlegend=False, height=300,
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
    )
    st.plotly_chart(fig_strip, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — RISK TABLE
# ═══════════════════════════════════════════════════════════════════════════════

with tab_table:
    st.header('User Risk Table')
    st.caption(f'Showing {len(filtered)} of {total} users')

    display = filtered[[
        'user_id', 'role', 'risk_score', 'risk_label',
        'if_score', 'lstm_score', 'sod_score', 'n_violations',
        'severity_max', 'is_anomalous',
    ]].copy()
    display.columns = [
        'User', 'Role', 'Risk Score', 'Risk Level',
        'IF Score', 'LSTM Score', 'SoD Score', 'SoD Violations',
        'SoD Severity', 'Flagged (GT)',
    ]
    display['IF Score']   = display['IF Score'].round(3)
    display['LSTM Score'] = display['LSTM Score'].round(3)
    display['SoD Score']  = display['SoD Score'].round(3)

    def color_risk(val):
        color = LABEL_COLOR.get(val, '#94a3b8')
        return f'background-color: {color}22; color: {color}; font-weight: 600'

    def color_score(val):
        if val >= 75: return 'color: #ef4444'
        if val >= 55: return 'color: #f97316'
        if val >= 35: return 'color: #f59e0b'
        return 'color: #22c55e'

    styled = (
        display.style
        .applymap(color_risk, subset=['Risk Level'])
        .applymap(color_score, subset=['Risk Score'])
        .format({'Risk Score': '{:.1f}', 'IF Score': '{:.3f}',
                 'LSTM Score': '{:.3f}', 'SoD Score': '{:.3f}'})
        .background_gradient(subset=['Risk Score'], cmap='RdYlGn_r', vmin=0, vmax=100)
    )
    st.dataframe(styled, use_container_width=True, height=520)

    csv = display.to_csv(index=False).encode()
    st.download_button('⬇ Export CSV', csv, 'risk_scores.csv', 'text/csv')

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — USER DRILL-DOWN
# ═══════════════════════════════════════════════════════════════════════════════

with tab_drill:
    st.header('User Drill-Down')

    selected_user = st.selectbox(
        'Select a user',
        options=filtered['user_id'].tolist(),
        format_func=lambda u: (
            f"{u}  [{filtered.set_index('user_id').loc[u, 'risk_label']}]  "
            f"Score: {filtered.set_index('user_id').loc[u, 'risk_score']:.1f}"
        ),
    )

    if selected_user and logs_df is not None:
        urow  = risk_df.set_index('user_id').loc[selected_user]
        ulogs = logs_df[logs_df['user_id'] == selected_user].copy()

        label = urow['risk_label']
        color = LABEL_COLOR[label]

        # KPI strip
        kc1, kc2, kc3, kc4 = st.columns(4)
        kc1.metric('Risk Score', f"{urow['risk_score']:.1f} / 100")
        kc2.metric('Role', urow['role'])
        kc3.metric('SoD Violations', int(urow['n_violations']))
        kc4.metric('Total Transactions', len(ulogs))

        st.markdown(
            f'<span class="risk-badge" style="background:{color}33;color:{color}">'
            f'● {label} Risk</span>',
            unsafe_allow_html=True,
        )
        st.divider()

        col_a, col_b = st.columns([2, 1])

        with col_a:
            st.subheader('Transaction Timeline')
            ulogs['date'] = ulogs['timestamp'].dt.date
            daily = ulogs.groupby(['date', 'module']).size().reset_index(name='count')
            fig_time = px.bar(
                daily, x='date', y='count', color='module',
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig_time.update_layout(
                height=300, paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', font_color='white',
                legend_title='Module',
            )
            st.plotly_chart(fig_time, use_container_width=True)

        with col_b:
            st.subheader('Score Breakdown')
            scores = {
                'Isolation Forest': urow['if_score'],
                'LSTM Autoencoder': urow['lstm_score'],
                'SoD Score':        urow['sod_score'],
            }
            fig_radar = go.Figure(go.Bar(
                x=list(scores.values()),
                y=list(scores.keys()),
                orientation='h',
                marker_color=['#6366f1', '#06b6d4', '#f59e0b'],
            ))
            fig_radar.update_layout(
                height=300, xaxis_range=[0, 1],
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='white', margin=dict(l=0),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        st.subheader('Hourly Activity Heatmap')
        ulogs['hour']  = ulogs['timestamp'].dt.hour
        ulogs['dow']   = ulogs['timestamp'].dt.day_name()
        DOW_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        heat = ulogs.groupby(['dow', 'hour']).size().reset_index(name='count')
        heat['dow'] = pd.Categorical(heat['dow'], categories=DOW_ORDER, ordered=True)
        heat = heat.sort_values('dow')
        fig_heat = px.density_heatmap(
            heat, x='hour', y='dow', z='count',
            color_continuous_scale='Inferno',
            nbinsx=24,
        )
        fig_heat.update_layout(
            height=280, paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)', font_color='white',
            xaxis_title='Hour of Day', yaxis_title='',
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader('Recent Transactions')
        recent = ulogs.sort_values('timestamp', ascending=False).head(50)[[
            'timestamp', 'transaction_code', 'module', 'amount', 'duration_sec', 'success'
        ]]
        recent['amount'] = recent['amount'].apply(
            lambda x: f'${x:,.0f}' if pd.notna(x) else '—'
        )
        st.dataframe(recent, use_container_width=True, height=280)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SOD VIOLATIONS
# ═══════════════════════════════════════════════════════════════════════════════

with tab_sod:
    st.header('Segregation of Duties Violations')

    from sod_checker import get_rule_details, SOD_MATRIX
    rules_df = get_rule_details()

    st.subheader('SoD Matrix Reference')
    sev_color = {'Critical': '#ef4444', 'High': '#f97316', 'Medium': '#f59e0b'}

    def color_sev(val):
        c = sev_color.get(val, '#94a3b8')
        return f'color: {c}; font-weight: 600'

    st.dataframe(
        rules_df.style.applymap(color_sev, subset=['severity']),
        use_container_width=True, height=350,
    )

    st.divider()
    st.subheader('Users with SoD Violations')

    violators = risk_df[risk_df['n_violations'] > 0][[
        'user_id', 'role', 'n_violations', 'severity_max',
        'violated_descriptions', 'risk_score', 'risk_label',
    ]].copy()
    violators = violators.sort_values('n_violations', ascending=False)

    if violators.empty:
        st.info('No SoD violations detected in the current dataset.')
    else:
        st.caption(f'{len(violators)} users with at least one SoD conflict')

        sev_filter = st.multiselect(
            'Filter by severity',
            ['Critical', 'High', 'Medium', 'None'],
            default=['Critical', 'High', 'Medium'],
        )
        violators = violators[violators['severity_max'].isin(sev_filter)]

        for _, row in violators.iterrows():
            with st.expander(
                f"**{row['user_id']}** — {row['role']}  |  "
                f"{row['n_violations']} violation(s)  |  "
                f"Risk: {row['risk_score']:.1f}"
            ):
                for desc in row['violated_descriptions']:
                    sev = next(
                        (r.severity for r in SOD_MATRIX if r.description == desc), 'Medium'
                    )
                    c = sev_color.get(sev, '#94a3b8')
                    st.markdown(
                        f'<span class="risk-badge" style="background:{c}22;color:{c}">⚠ {sev}</span> '
                        f'{desc}',
                        unsafe_allow_html=True,
                    )

        # Summary bar
        st.subheader('Violations by Role')
        role_viol = (
            violators.groupby('role')['n_violations'].sum().reset_index()
            .sort_values('n_violations', ascending=False)
        )
        fig_bar = px.bar(
            role_viol, x='role', y='n_violations',
            color='n_violations', color_continuous_scale='Reds',
        )
        fig_bar.update_layout(
            height=300, paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)', font_color='white',
            showlegend=False, coloraxis_showscale=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
